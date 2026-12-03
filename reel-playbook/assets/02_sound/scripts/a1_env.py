import numpy as np, soundfile as sf, sys
from scipy import signal
D=sys.argv[1]
x,sr=sf.read(D+'/audio/full44k_st.wav')
L,R=x[:,0],x[:,1]; M=(L+R)/2; S=(L-R)/2
print('sr',sr,'dur',len(M)/sr)
print('corr L/R overall', np.corrcoef(L,R)[0,1])
def rms_db(v,win,hop):
    n=(len(v)-win)//hop+1
    idx=np.arange(n)*hop
    r=np.array([np.sqrt(np.mean(v[i:i+win]**2)+1e-12) for i in idx])
    return (idx+win/2)/sr, 20*np.log10(r)
t,mdb=rms_db(M,int(.25*sr),int(.25*sr))
_,sdb=rms_db(S,int(.25*sr),int(.25*sr))
np.save(D+'/audio/env250_mid.npy',np.vstack([t,mdb,sdb]))
# bands
def band(v,lo,hi):
    sos=signal.butter(6,[lo,hi] if lo>0 else hi,btype='band' if lo>0 else 'low',fs=sr,output='sos')
    return signal.sosfiltfilt(sos,v)
sub=band(M,0,100); low=band(M,100,300); voice=band(M,300,3400); hi=band(M,5000,16000)
bands={}
for name,v in [('sub<100',sub),('100-300',low),('300-3.4k',voice),('5-16k',hi)]:
    bands[name]=rms_db(v,int(.25*sr),int(.25*sr))[1]
np.save(D+'/audio/env250_bands.npy',np.vstack([bands[k] for k in bands]))
# per 2s summary
print('\n t   midRMS  sideRMS  S-M  sub<100  100-300 300-3.4k 5-16k')
for s in np.arange(0,129,2):
    m=(t>=s)&(t<s+2)
    vals=[mdb[m].mean(), sdb[m].mean(), sdb[m].mean()-mdb[m].mean()]+[bands[k][m].mean() for k in bands]
    print(f'{s:5.0f} '+' '.join(f'{v:7.1f}' for v in vals))
