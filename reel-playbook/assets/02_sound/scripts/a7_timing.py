import numpy as np, soundfile as sf, sys, re
from scipy import signal
D=sys.argv[1]
x,sr=sf.read(D+'/audio/sep_fg.wav')
sos=signal.butter(4,[800,4500],btype='band',fs=sr,output='sos')
v=signal.sosfiltfilt(sos,x)
hop=int(0.01*sr)
e=np.array([np.sqrt(np.mean(v[i:i+2*hop]**2)) for i in range(0,len(v)-2*hop,hop)])
edb=20*np.log10(e+1e-9); te=np.arange(len(e))*0.01+0.01
# local threshold: rolling 2s 95th percentile minus 22 dB, floor at global 25th pct + 6
from scipy.ndimage import maximum_filter1d, uniform_filter1d
sm=uniform_filter1d(edb,5)
pk=maximum_filter1d(sm,301)
thr=np.maximum(pk-24, np.percentile(sm,20)+6)
on=sm>thr
# close gaps <80 ms, remove blips <60ms
def runs(b):
    d=np.diff(np.r_[0,b.astype(int),0]); s=np.where(d==1)[0]; e_=np.where(d==-1)[0]; return list(zip(s,e_))
r=runs(on)
merged=[]
for s,e_ in r:
    if merged and s-merged[-1][1]<8: merged[-1]=(merged[-1][0],e_)
    else: merged.append((s,e_))
merged=[(s,e_) for s,e_ in merged if e_-s>=6]
segs=[(te[s],te[e_-1]) for s,e_ in merged]
gaps=[(segs[i][1],segs[i+1][0]) for i in range(len(segs)-1)]
np.save(D+'/audio/vad_segs.npy',np.array(segs))
words=[(w,float(q)) for w,q in re.findall(r'(\S+)@([\d.]+)',open(D+'/transcript.txt').read())]
W=len(words); print('words',W,'first',words[0],'last',words[-1])
# assign each word an end = last VAD-on time before next word start
starts=np.array([q for _,q in words])
# pause after word i: overlap of VAD gaps within (start_i, start_{i+1})
pause=[]
for i in range(W):
    a=starts[i]; b=starts[i+1] if i+1<W else starts[i]+1.0
    p=sum(max(0,min(g1,b)-max(g0,a)) for g0,g1 in gaps if g1-g0>=0.12)
    pause.append(p)
pause=np.array(pause)
ioi=np.diff(starts)
punct=np.array([w[-1] in '.?!' for w,_ in words]); comma=np.array([w[-1]==',' for w,_ in words])
P=pause[:-1]
print('\nPause (VAD silent time >=120ms between word onsets), seconds:')
for lab,m in [('after sentence end',punct[:-1]),('after comma',comma[:-1]),('word-internal (no punct)',~punct[:-1]&~comma[:-1])]:
    q=P[m]; print(f'{lab:28s} n={m.sum():3d} mean={q.mean():.2f} median={np.median(q):.2f} p90={np.percentile(q,90):.2f} max={q.max():.2f}  share>0.15s={np.mean(q>0.15)*100:.0f}%')
print('IOI after sentence end: median %.2f s; mid-sentence median %.2f s'%(np.median(ioi[punct[:-1]]),np.median(ioi[~punct[:-1]&~comma[:-1]])))
order=np.argsort(-P)[:15]
print('\nTop 15 pauses:')
for i in order:
    ctx=' '.join(w for w,_ in words[max(0,i-3):i+1])+'  ||  '+' '.join(w for w,_ in words[i+1:i+4])
    print(f'{starts[i]:7.2f}->{starts[i+1]:7.2f} pause {P[i]:.2f}s  | {ctx}')
# sentences
sents=[];cur=[]
for i,(w,q) in enumerate(words):
    cur.append(i)
    if w[-1] in '.?!': sents.append(cur);cur=[]
if cur: sents.append(cur)
print('\nPer sentence: start  words  span(s)  WPM(span incl. internal pauses)  pause_after  text')
srows=[]
for s in sents:
    i0,i1=s[0],s[-1]
    end=starts[i1+1]-pause[i1] if i1+1<W else starts[i1]+0.45
    span=end-starts[i0]; wpm=len(s)/span*60
    srows.append((starts[i0],len(s),span,wpm,pause[i1]))
    print(f'{starts[i0]:7.2f} {len(s):3d} {span:5.2f} {wpm:6.0f}  {pause[i1]:.2f}  '+' '.join(words[k][0] for k in s))
sr_=np.array(srows)
print('\nsentence length words: mean %.1f median %.0f max %d; sentences<=4 words: %d of %d'%(sr_[:,1].mean(),np.median(sr_[:,1]),sr_[:,1].max(),(sr_[:,1]<=4).sum(),len(sr_)))
print('sentence span s: mean %.2f'%sr_[:,2].mean())
acts=[(0,31.1,'A1 setup (prompt->build->click)'),(31.1,47.2,'A2 time-stop (boil->red->snap back)'),(47.2,52.7,'A3 deflation (out of credits)'),(52.7,79.0,'A4 dial / mug'),(79.0,108.2,'A5 deep slow (fly, float, chair, wall)'),(108.2,126.0,'A6 climax (Megan, ceiling, mouse)')]
print('\nPer act: words, duration, WPM(gross), articulation WPM (excl. pauses>=120ms), pause share')
for a,b,lab in acts:
    m=(starts>=a)&(starts<b); n=m.sum()
    dur=b-a
    sil=sum(max(0,min(g1,b)-max(g0,a)) for g0,g1 in gaps if g1-g0>=0.12)
    print(f'{lab:42s} {n:3d} {dur:5.1f}s {n/dur*60:5.0f} {n/(dur-sil)*60:5.0f}  {sil/dur*100:4.0f}%')
a,b=0,starts[-1]+0.45
sil=sum(max(0,min(g1,b)-max(g0,a)) for g0,g1 in gaps if g1-g0>=0.12)
print(f'{"WHOLE VO (0-122.9)":42s} {W:3d} {b:5.1f}s {W/b*60:5.0f} {W/(b-sil)*60:5.0f}  {sil/b*100:4.0f}%')
print('\nWhisper segment WPM:')
for m in re.finditer(r'\[\s*([\d.]+)-\s*([\d.]+)\] (.*)',open(D+'/transcript.txt').read()):
    a,b,txt=float(m.group(1)),float(m.group(2)),m.group(3); n=len(txt.split())
    print(f'{a:6.2f}-{b:6.2f} {n:3d}w {n/(b-a)*60:4.0f} wpm  {txt[:60]}')
