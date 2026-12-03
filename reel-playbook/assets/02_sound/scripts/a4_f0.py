import numpy as np, soundfile as sf, sys, re, librosa
D=sys.argv[1]
y,sr=librosa.load(D+'/audio/sep_fg.wav',sr=16000)
hop=160
f0,vf,vp=librosa.pyin(y,fmin=60,fmax=350,sr=sr,frame_length=1024,hop_length=hop)
t=librosa.times_like(f0,sr=sr,hop_length=hop)
np.save(D+'/audio/f0.npy',np.vstack([t,f0,vp]))
v=vf&(vp>0.5)
F=f0[v]; T=t[v]
st=12*np.log2(F/100)
print('voiced frames',v.sum(),'of',len(v))
print('F0 Hz percentiles 5/25/50/75/95:',np.percentile(F,[5,25,50,75,95]).round(1))
print('mean %.1f Hz  sd %.2f semitones  range(5-95) %.1f st'%(F.mean(),st.std(),np.percentile(st,95)-np.percentile(st,5)))
words=[(w,float(tt)) for w,tt in re.findall(r'(\S+)@([\d.]+)',open(D+'/transcript.txt').read())]
# per-sentence f0 median, start/end trend
sents=[];cur=[]
for i,(w,tt) in enumerate(words):
    cur.append((w,tt))
    if w[-1] in '.?!': sents.append(cur);cur=[]
if cur: sents.append(cur)
print('\nPer sentence: start end | medF0 | p10-p90 st | first-third vs last-third median (semitone drop) | text')
rows=[]
for k,s in enumerate(sents):
    a=s[0][1]; b=sents[k+1][0][1] if k+1<len(sents) else s[-1][1]+0.6
    b=min(b,s[-1][1]+0.7)
    m=(T>=a)&(T<b)
    if m.sum()<10: continue
    ss=st[m]; n=len(ss)
    drop=np.median(ss[2*n//3:])-np.median(ss[:n//3])
    rows.append((a,b,np.median(F[m]),np.percentile(ss,90)-np.percentile(ss,10),drop))
    print(f'{a:6.2f} {b:6.2f} | {np.median(F[m]):5.1f} | {np.percentile(ss,90)-np.percentile(ss,10):4.1f} | {drop:+5.1f} | '+' '.join(w for w,_ in s))
r=np.array(rows)
print('\nmean sentence pitch span p10-p90: %.1f st; mean within-sentence drop %.1f st; share of sentences falling: %.0f%%'%(r[:,3].mean(),r[:,4].mean(),100*(r[:,4]<0).mean()))
print('\nPer 10s window: median F0, span')
for s in range(0,130,10):
    m=(T>=s)&(T<s+10)
    if m.sum()>20: print(s, np.median(F[m]).round(1), (np.percentile(st[m],90)-np.percentile(st[m],10)).round(1))
