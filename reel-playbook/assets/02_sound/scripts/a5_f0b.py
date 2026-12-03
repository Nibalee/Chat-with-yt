import numpy as np, soundfile as sf, sys, re, librosa
from scipy import signal, ndimage
D=sys.argv[1]
y,sr=librosa.load(D+'/audio/full44k.wav',sr=16000)
# pyin on mix
hop=160
f0,vf,vp=librosa.pyin(y,fmin=65,fmax=300,sr=sr,frame_length=2048,hop_length=hop)
t=librosa.times_like(f0,sr=sr,hop_length=hop)
# SHS on background-subtracted spectrum
nfft=4096
f,ts,Z=signal.stft(y,sr,nperseg=1024,noverlap=1024-hop,nfft=nfft,window='hann')
A=np.abs(Z)
B=ndimage.median_filter(A,size=(1,301),mode='nearest')  # 3 s
Fg=np.maximum(A-1.5*B,0)
L=np.log1p(Fg/ (np.percentile(Fg,99)+1e-9)*100)
cands=np.arange(65,300,1.0)
H=8; w=0.85**np.arange(H)
idx=np.array([[c*(h+1) for h in range(H)] for c in cands])/ (sr/nfft)
S=np.zeros((len(cands),L.shape[1]))
for h in range(H):
    S+=w[h]*L[np.clip(np.round(idx[:,h]).astype(int),0,L.shape[0]-1)]
best=cands[S.argmax(0)]; sc=S.max(0)
# VO activity 1-4k on fg
m=(f>=1000)&(f<=4000); vo=10*np.log10((Fg[m]**2).sum(0)+1e-12)
act=(vo>np.percentile(vo,35))&(sc>np.percentile(sc,40))
ts=ts[:len(best)]
np.save(D+'/audio/f0_shs.npy',np.vstack([ts,best,act]))
# pyin agreement
pi=np.interp(ts,t,np.nan_to_num(f0))
agree=act&(pi>0)&(np.abs(12*np.log2(np.maximum(pi,1)/best))<1.0)
print('frames active',act.sum(),' pyin agrees with SHS (within 1 st):',agree.sum())
F=best[agree]; T=ts[agree]; np.save(D+'/audio/f0_consensus.npy',np.vstack([T,F]))
st=12*np.log2(F/100)
print('Consensus F0 percentiles 5/25/50/75/95:',np.percentile(F,[5,25,50,75,95]).round(1),' mean',F.mean().round(1))
print('SD %.2f st; p5-p95 range %.1f st'%(st.std(),np.percentile(st,95)-np.percentile(st,5)))
words=[(w,float(tt)) for w,tt in re.findall(r'(\S+)@([\d.]+)',open(D+'/transcript.txt').read())]
sents=[];cur=[]
for w,tt in words:
    cur.append((w,tt))
    if w[-1] in '.?!': sents.append(cur);cur=[]
rows=[]
print('\nstart  medF0  p10  p90  span  first3rd->last3rd  final-word-F0  text')
for k,s in enumerate(sents):
    a=s[0][1]; b=min(sents[k+1][0][1] if k+1<len(sents) else 999, s[-1][1]+0.7)
    mm=(T>=a)&(T<b)
    if mm.sum()<15: print(f'{a:6.2f}  (too few frames) '+' '.join(w for w,_ in s)); continue
    ss=st[mm]; n=len(ss); drop=np.median(ss[2*n//3:])-np.median(ss[:n//3])
    fw=(T>=s[-1][1])&(T<b); fwf=np.median(F[fw]) if fw.sum()>3 else np.nan
    rows.append((a,np.median(F[mm]),np.percentile(ss,90)-np.percentile(ss,10),drop,fwf))
    print(f'{a:6.2f} {np.median(F[mm]):6.1f} {np.percentile(F[mm],10):5.0f} {np.percentile(F[mm],90):5.0f} {np.percentile(ss,90)-np.percentile(ss,10):5.1f}  {drop:+5.1f}  {fwf:6.1f}  '+' '.join(w for w,_ in s))
r=np.array(rows)
print('\nmean span %.1f st, mean drop %.1f st, falling share %.0f%%, median final-word F0 %.1f'%(r[:,2].mean(),r[:,3].mean(),100*(r[:,3]<0).mean(),np.nanmedian(r[:,4])))
print('\nwindows: t  medF0  p10  p90  frames')
for a,b,lab in [(0,31,'act1 setup'),(31,46.2,'time-stop'),(46.2,52.5,'out of credits'),(52.5,79,'dial/mug'),(79,96,'red/fly/float'),(96,108.3,'wall'),(108.3,126,'Megan/ceiling')]:
    mm=(T>=a)&(T<b)
    print(lab,a,b,np.median(F[mm]).round(1),np.percentile(F[mm],10).round(0),np.percentile(F[mm],90).round(0),mm.sum())
mm=(T>=43.0)&(T<45.3); print('43.0-45.3 "And this one might not see":',np.percentile(F[mm],[10,50,90]).round(1) if mm.sum() else 'n/a', mm.sum())
