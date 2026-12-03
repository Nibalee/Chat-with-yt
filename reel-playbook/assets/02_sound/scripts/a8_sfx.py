import numpy as np, soundfile as sf, sys, re, librosa
from scipy import signal, ndimage
D=sys.argv[1]
x,sr=sf.read(D+'/audio/full44k_st.wav'); S=(x[:,0]-x[:,1])/2; M=x.mean(1)
words=[(w,float(q)) for w,q in re.findall(r'(\S+)@([\d.]+)',open(D+'/transcript.txt').read())]
segs=np.load(D+'/audio/vad_segs.npy')
def inspeech(t): return any(a-0.03<=t<=b+0.03 for a,b in segs)
hop=441 # 10ms
def env(v,lo,hi):
    sos=signal.butter(4,[lo,hi],btype='band',fs=sr,output='sos'); u=signal.sosfiltfilt(sos,v)
    e=np.sqrt(ndimage.uniform_filter1d(u**2,hop*3)[::hop]); return 20*np.log10(e+1e-9)
t=np.arange(len(M)//hop+1)[:len(env(S,40,120))]*hop/sr
bands={'side_sub40-120':env(S,40,120),'side_120-2k':env(S,120,2000),'side_2k-12k':env(S,2000,12000),'mid_sub30-90':env(M,30,90),'mid_6k-14k':env(M,6000,14000)}
print('Side-channel / band transient events (rise >= 9 dB within 60 ms over 1s local median):')
ev=[]
for name,e in bands.items():
    med=ndimage.median_filter(e,101)
    rise=e-np.r_[np.full(6,e[0]),e[:-6]]
    cand=np.where((rise>9)&(e>med+8))[0]
    last=-1e9
    for c in cand:
        if t[c]-last>0.35:
            pk=c+np.argmax(e[c:c+30]); ev.append((t[c],name,e[pk]-med[c],inspeech(t[c])))
        last=t[c]
ev.sort()
for tt,n,h,sp in ev:
    nearest=min(words,key=lambda w:abs(w[1]-tt))
    print(f'{tt:7.2f}  {n:15s} +{h:4.1f} dB  {"(during VO)" if sp else "(VO gap)":12s} near "{nearest[0]}"@{nearest[1]}')
# sustained non-speech layers: per-second side 120-2k minus pad baseline, mid sub
print('\nPer-second sustained layers (dB): side_sub  side_mid  side_hi  mid_sub  mid_air')
for s in range(0,129):
    k=(t>=s)&(t<s+1)
    print(s, ' '.join(f'{np.median(e[k]):6.1f}' for e in bands.values()))
