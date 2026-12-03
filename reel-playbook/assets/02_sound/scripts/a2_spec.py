import numpy as np, soundfile as sf, sys, re
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import signal
D=sys.argv[1]
x,sr=sf.read(D+'/audio/full44k_st.wav'); M=x.mean(1); S=(x[:,0]-x[:,1])/2
words=[(w,float(t)) for w,t in re.findall(r'(\S+)@([\d.]+)',open(D+'/transcript.txt').read())]
def spec(v,t0,t1,fmax,fn,title,nper=4096,log=False):
    seg=v[int(t0*sr):int(t1*sr)]
    f,t,Z=signal.spectrogram(seg,sr,nperseg=nper,noverlap=nper*3//4,window='hann')
    Zd=10*np.log10(Z+1e-14)
    fig,ax=plt.subplots(figsize=(16,6))
    m=f<=fmax
    ax.pcolormesh(t+t0,f[m],Zd[m],vmin=Zd[m].max()-90,vmax=Zd[m].max(),shading='auto',cmap='magma')
    if log: ax.set_yscale('symlog',linthresh=100)
    for w,tw in words:
        if t0<=tw<=t1: ax.axvline(tw,color='c',lw=.4,alpha=.6); ax.text(tw,fmax*0.97 if not log else fmax*0.8,w,color='w',fontsize=6,rotation=90,va='top')
    ax.set_title(title); ax.set_xlabel('s'); ax.set_ylabel('Hz')
    fig.tight_layout(); fig.savefig(fn,dpi=80); plt.close(fig)
spec(M,0,129,8000,D+'/audio/spec_full_8k.png','Full reel mid 0-8kHz',nper=4096)
spec(M,0,129,500,D+'/audio/spec_full_low500.png','Full reel mid 0-500Hz',nper=16384)
spec(S,0,129,8000,D+'/audio/spec_full_side.png','Full reel SIDE (L-R) 0-8kHz',nper=4096)
for a,b in [(0,30),(28,54),(52,80),(76,104),(100,129)]:
    spec(M,a,b,6000,D+f'/audio/spec_{a:03d}_{b:03d}.png',f'mid {a}-{b}s 0-6kHz',nper=2048)
    spec(M,a,b,600,D+f'/audio/spec_low_{a:03d}_{b:03d}.png',f'mid {a}-{b}s 0-600Hz',nper=16384)
