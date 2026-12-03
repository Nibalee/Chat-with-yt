import numpy as np, soundfile as sf, sys, re
from scipy import signal, ndimage
D=sys.argv[1]
x,sr=sf.read(D+'/audio/full44k.wav')
nfft=8192; hop=1024
f,t,Z=signal.stft(x,sr,nperseg=nfft,noverlap=nfft-hop,window='hann')
A=np.abs(Z); t=t
def bandsum(lo,hi): m=(f>=lo)&(f<=hi); return 20*np.log10(np.sqrt((A[m]**2).sum(0))+1e-9)
l110=bandsum(105,115); l220=bandsum(215,225)
vo=bandsum(1000,4000)
# speech activity: vo band above adaptive threshold
thr=np.percentile(vo,30)+8
act=vo>thr
np.save(D+'/audio/stft_track.npy',np.vstack([t,l110,l220,vo]))
print('VO 1-4k pct 10/30/50/90:',np.percentile(vo,[10,30,50,90]).round(1),'thr',round(thr,1))
print('110Hz line: mean during speech-active %.1f dB, during inactive %.1f dB'%(l110[act].mean(),l110[~act].mean()))
print('220Hz line: active %.1f inactive %.1f'%(l220[act].mean(),l220[~act].mean()))
# per 4s 110 line median
print('t  l110_med l220_med  vo_med')
for s in range(0,129,4):
    m=(t>=s)&(t<s+4); print(s, np.median(l110[m]).round(1), np.median(l220[m]).round(1), np.median(vo[m]).round(1))
# background via long temporal median (3 s) on magnitude
k=int(3*sr/hop)|1
B=ndimage.median_filter(A,size=(1,k),mode='nearest')
Bp=np.minimum(B,A)
F=np.maximum(A-Bp,0)
mask_b=Bp/(A+1e-9)
_,bed=signal.istft(Z*mask_b,sr,nperseg=nfft,noverlap=nfft-hop,window='hann')
_,fg=signal.istft(Z*(1-mask_b),sr,nperseg=nfft,noverlap=nfft-hop,window='hann')
bed=bed[:len(x)]; fg=fg[:len(x)]
sf.write(D+'/audio/sep_bed.wav',bed,sr); sf.write(D+'/audio/sep_fg.wav',fg,sr)
def r(v,a,b): s=v[int(a*sr):int(b*sr)]; return 20*np.log10(np.sqrt(np.mean(s**2))+1e-12)
print('\nsection  mix  bed(stationary)  fg(VO+transients)  fg-bed')
for a,b in [(0,31),(31,46.1),(46.1,52),(52,79),(79,96),(96,108.3),(108.3,118),(118,126),(126,128.9),(0,128.9)]:
    print(f'{a:6.1f}-{b:6.1f} {r(x,a,b):6.1f} {r(bed,a,b):6.1f} {r(fg,a,b):6.1f} {r(fg,a,b)-r(bed,a,b):6.1f}')
