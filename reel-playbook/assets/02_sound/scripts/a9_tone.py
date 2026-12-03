import numpy as np, soundfile as sf, sys, librosa
from scipy import signal
D=sys.argv[1]
b,sr=librosa.load(D+'/audio/sep_bed.wav',sr=22050)
C=librosa.feature.chroma_cqt(y=b,sr=sr,hop_length=512,fmin=librosa.note_to_hz('A1'),n_octaves=5)
t=librosa.times_like(C,sr=sr,hop_length=512)
names=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
print('Bed chroma, top-3 pitch classes per 4 s (weight):')
for s in range(0,129,4):
    k=(t>=s)&(t<s+4); v=C[:,k].mean(1); o=np.argsort(-v)[:4]
    print(f'{s:4d} '+'  '.join(f'{names[i]}({v[i]:.2f})' for i in o))
v=C.mean(1); o=np.argsort(-v); print('Whole:', ' '.join(f'{names[i]}:{v[i]:.2f}' for i in o))
# peak frequencies in bed spectrum per section
x,sr2=sf.read(D+'/audio/sep_bed.wav')
for a,bb in [(0,31),(31,46),(47,79),(79,108),(108,123),(126,128.9)]:
    seg=x[int(a*sr2):int(bb*sr2)]
    f,P=signal.welch(seg,sr2,nperseg=32768)
    m=(f>50)&(f<1200); Pd=10*np.log10(P[m]+1e-15); ff=f[m]
    pk,_=signal.find_peaks(Pd,prominence=6,distance=4)
    top=pk[np.argsort(-Pd[pk])][:10]
    print(f'{a}-{bb}s peaks:',', '.join(f'{ff[i]:.0f}Hz({librosa.hz_to_note(ff[i])})' for i in sorted(top)))
