import numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=sys.argv[1]; out=sys.argv[2]
t,M,S=np.load(D+'/audio/ebur_MS.npy')
env=np.load(D+'/audio/env250_mid.npy'); bands=np.load(D+'/audio/env250_bands.npy')
f0=np.load(D+'/audio/f0_consensus.npy')
ink='#3d3d3a'; acc='#2f6fb3'; grid='#e4e2dc'
fig,ax=plt.subplots(4,1,figsize=(14,9),sharex=True)
acts=[(0,31.1,'A1 setup'),(31.1,46.1,'A2 time-stop'),(46.1,52.7,'A3 out of credits'),(52.7,79,'A4 dial / mug'),(79,108.2,'A5 deeper slow'),(108.2,126,'A6 climax'),(126,129,'title')]
for a in ax:
    for i,(s,e,l) in enumerate(acts):
        if i%2==0: a.axvspan(s,e,color='#f3f1ec',zorder=0)
    a.grid(axis='y',color=grid,lw=.6); a.spines[['top','right']].set_visible(False)
    a.tick_params(colors=ink,labelsize=8)
for s,e,l in acts: ax[0].text((s+e)/2,-4,l,ha='center',fontsize=8,color=ink)
ax[0].plot(t,M,color=acc,lw=1); ax[0].axhline(-14.1,color=ink,lw=.8,ls='--'); ax[0].text(129.5,-14.1,'I = -14.1 LUFS',fontsize=7,color=ink,va='center')
ax[0].set_ylim(-40,-2); ax[0].set_ylabel('Momentary\nloudness (LUFS)',fontsize=8,color=ink)
tt=env[0]
ax[1].plot(tt,bands[0],color=acc,lw=1); ax[1].set_ylabel('Sub-bass <100 Hz\n(dBFS, 250 ms)',fontsize=8,color=ink)
ax[2].plot(tt,env[2],color=acc,lw=1); ax[2].set_ylabel('Side channel L-R\n(dBFS, 250 ms)',fontsize=8,color=ink)
k=f0[1]>0
ax[3].plot(f0[0][k],f0[1][k],'.',color=acc,ms=1.5); ax[3].set_ylim(50,320); ax[3].set_ylabel('VO F0 (Hz, SHS+pYIN\nconsensus frames)',fontsize=8,color=ink)
ax[3].set_xlabel('seconds',fontsize=8,color=ink); ax[3].set_xlim(0,129)
fig.suptitle('Reel audio timeline: loudness, sub-bass layer, stereo width, narrator pitch',fontsize=11,color=ink,x=0.01,ha='left')
fig.tight_layout(); fig.savefig(out,dpi=90)
