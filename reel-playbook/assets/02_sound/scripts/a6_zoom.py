import numpy as np, soundfile as sf, sys, re
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import signal
D=sys.argv[1]; a=float(sys.argv[2]); b=float(sys.argv[3]); fmax=float(sys.argv[4]); out=sys.argv[5]
nper=int(sys.argv[6]) if len(sys.argv)>6 else 4096
x,sr=sf.read(D+'/audio/full44k.wav')
seg=x[int(a*sr):int(b*sr)]
f,t,Z=signal.spectrogram(seg,sr,nperseg=nper,noverlap=nper-256,window='hann')
Zd=10*np.log10(Z+1e-14); m=f<=fmax
fig,ax=plt.subplots(figsize=(16,6))
ax.pcolormesh(t+a,f[m],Zd[m],vmin=Zd[m].max()-80,vmax=Zd[m].max(),shading='auto',cmap='magma')
d=np.load(D+'/audio/f0_shs.npy'); tt,ff,act=d
k=(tt>=a)&(tt<b)&(act>0)
if fmax<=1200: ax.plot(tt[k],ff[k],'c.',ms=2)
words=[(w,float(q)) for w,q in re.findall(r'(\S+)@([\d.]+)',open(D+'/transcript.txt').read())]
for w,q in words:
    if a<=q<=b: ax.axvline(q,color='w',lw=.4,alpha=.5); ax.text(q,fmax*0.98,w,color='w',fontsize=8,rotation=90,va='top')
ax.set_xlabel('s');ax.set_ylabel('Hz');ax.set_title(out)
fig.tight_layout();fig.savefig(D+'/audio/'+out,dpi=80)
