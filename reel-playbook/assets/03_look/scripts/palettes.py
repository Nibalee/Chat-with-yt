import numpy as np, colorsys
from sklearn.cluster import KMeans
from PIL import Image, ImageDraw, ImageFont
R='/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/'
a=np.load(R+'look/frames4fps.npy')
def secs(*rngs):
    s=[]
    for r in rngs:
        if isinstance(r,tuple): s+=list(range(r[0],r[1]+1))
        else: s.append(r)
    return s
states={
 'A_normal_warm_room':secs(0,(2,4),8,(16,18),(22,25),(27,28),(31,36)),
 'B_ui_screens':secs((5,7),(10,15),(19,20),(29,30),(48,60)),
 'C_deep_red_timestop':secs((39,45)),
 'D_shade_redder_dial1':secs((62,75)),
 'E_amber_slowtime':secs((80,124)),
 'F_title_card':secs((126,128)),
}
out={}
sw=Image.new('RGB',(1200,90*len(states)+20),(250,250,250)); d=ImageDraw.Draw(sw)
for j,(k,ss) in enumerate(states.items()):
    idx=[i for i in range(len(a)) if int(i/4) in ss]
    px=a[idx].reshape(-1,3).astype(np.float32)
    rng=np.random.default_rng(0); px=px[rng.choice(len(px),min(len(px),60000),replace=False)]
    km=KMeans(n_clusters=7,n_init=4,random_state=0).fit(px)
    cnt=np.bincount(km.labels_,minlength=7)/len(px)
    order=np.argsort(-cnt)
    cols=[(tuple(int(round(v)) for v in km.cluster_centers_[o]),cnt[o]) for o in order]
    # sort by luma for presentation
    cols.sort(key=lambda c:0.2126*c[0][0]+0.7152*c[0][1]+0.0722*c[0][2])
    out[k]=cols
    d.text((10,20+90*j),k,fill=(0,0,0))
    x=260
    for c,w in cols:
        ww=max(60,int(900*w))
        d.rectangle([x,10+90*j,x+ww,80+90*j],fill=c)
        hx='#%02X%02X%02X'%c
        Y=(0.2126*c[0]+0.7152*c[1]+0.0722*c[2])/255
        d.text((x+3,62+90*j),hx,fill=(255,255,255) if Y<0.5 else (0,0,0))
        d.text((x+3,14+90*j),f'{w*100:.0f}%',fill=(255,255,255) if Y<0.5 else (0,0,0))
        x+=ww+4
    print(k, ' '.join('#%02X%02X%02X(%.0f%%)'%(c+(w*100,)) for c,w in cols))
sw.save(R+'look/palettes_kmeans.png')
