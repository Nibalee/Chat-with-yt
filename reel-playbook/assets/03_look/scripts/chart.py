import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/look/'
rows=json.load(open(R+'stats4fps.json')); a=np.load(R+'frames4fps.npy')
t=np.array([r['t'] for r in rows]); Y=np.array([r['Y'] for r in rows]); S=np.array([r['S'] for r in rows])
RB=np.array([r['R']/max(r['B'],0.01) if r['Y']>0.015 else np.nan for r in rows]); p5=np.array([r['Yp5'] for r in rows]); p95=np.array([r['Yp95'] for r in rows])
mean_rgb=a.reshape(len(a),-1,3).mean(1)/255
ink='#2B2B2B'; mute='#8A8A8A'; line='#1F4E79'
bands=[(0,34,'Normal warm (UI inserts interleaved)'),(38,45.5,'Deep red\ntime-stop'),(46,61,'Normal + UI'),(61,76,'"Shade\nredder"'),(77,80,'UI'),(80,125.5,'Amber-red slow time (dial up)'),(126,129,'Title')]
fig=plt.figure(figsize=(14,9),dpi=110)
gs=fig.add_gridspec(4,1,height_ratios=[0.55,1.6,1.1,1.1],hspace=0.12)
ax0=fig.add_subplot(gs[0]); ax0.imshow(mean_rgb[None,:,:],aspect='auto',extent=[0,t[-1]+0.25,0,1]); ax0.set_yticks([]); ax0.tick_params(labelbottom=False,length=0)
ax0.set_title('Grade over time: mean frame colour (4 fps), luma, saturation, warmth  |  reel 0-129 s',loc='left',fontsize=12,color=ink)
axs=[fig.add_subplot(gs[i],sharex=ax0) for i in (1,2,3)]
for ax in axs:
    for (s,e,l) in bands:
        if 'red' in l.lower() or 'amber' in l.lower() or 'title' in l.lower(): ax.axvspan(s,e,color='#EDEDED',lw=0)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color('#BBBBBB'); ax.spines['bottom'].set_color('#BBBBBB'); ax.tick_params(colors=mute,labelsize=9)
    ax.grid(axis='y',color='#E6E6E6',lw=0.8); ax.set_axisbelow(True)
axs[0].fill_between(t,p5,p95,color='#C9D6E3',lw=0); axs[0].plot(t,Y,color=line,lw=2)
axs[0].set_ylabel('Luma (0-1)\nline=mean, band=p5-p95',color=ink,fontsize=9); axs[0].set_ylim(0,1)
axs[0].axhline(0.78,color=mute,lw=1,ls=(0,(3,3))); axs[0].text(129,0.80,'p95 ceiling ~0.78: highlights never clip',ha='right',fontsize=8.5,color=mute)
for (s,e,l) in bands: axs[0].text((s+e)/2,0.97,l,ha='center',va='top',fontsize=8.5,color=ink)
axs[1].plot(t,S,color=line,lw=2); axs[1].set_ylabel('Mean saturation\n(HSV S)',color=ink,fontsize=9); axs[1].set_ylim(0.2,1)
axs[2].plot(t,RB,color=line,lw=2); axs[2].set_ylabel('Warmth: mean R / mean B\n(log scale)',color=ink,fontsize=9); axs[2].set_yscale('log'); axs[2].set_yticks([1.5,2,3,5,8]); axs[2].set_yticklabels(['1.5','2','3','5','8']); axs[2].minorticks_off()
axs[2].set_ylim(1.2,12); axs[2].set_xticks(range(0,130,10)); axs[2].set_xlabel('seconds',color=mute,fontsize=9)
for ax in axs[:2]: plt.setp(ax.get_xticklabels(),visible=False)
fig.savefig(R+'grade_curve.png',bbox_inches='tight',facecolor='white')
