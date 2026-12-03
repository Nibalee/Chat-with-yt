import subprocess, numpy as np, json, sys
R='/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/'
W,H=108,192
p=subprocess.run(['ffmpeg','-v','error','-i',R+'reel.mp4','-vf',f'fps=4,scale={W}:{H}','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True)
a=np.frombuffer(p.stdout,np.uint8).reshape(-1,H,W,3).astype(np.float32)/255
np.save(R+'look/frames4fps.npy',(a*255).astype(np.uint8))
n=a.shape[0]; t=np.arange(n)/4
r,g,b=a[...,0],a[...,1],a[...,2]
Y=0.2126*r+0.7152*g+0.0722*b
mx=a.max(-1); mn=a.min(-1); S=np.where(mx>0,(mx-mn)/np.maximum(mx,1e-6),0)
rows=[]
for i in range(n):
    rows.append(dict(t=t[i],Y=float(Y[i].mean()),Yp5=float(np.percentile(Y[i],5)),Yp95=float(np.percentile(Y[i],95)),S=float(S[i].mean()),R=float(r[i].mean()),G=float(g[i].mean()),B=float(b[i].mean())))
json.dump(rows,open(R+'look/stats4fps.json','w'))
# per second
print('sec  Y    p5   p95   Sat   R    G    B   R/B')
for s in range(int(t[-1])+1):
    m=[x for x in rows if int(x['t'])==s]
    k={kk:np.mean([x[kk] for x in m]) for kk in ['Y','Yp5','Yp95','S','R','G','B']}
    print(f"{s:3d} {k['Y']:.2f} {k['Yp5']:.2f} {k['Yp95']:.2f} {k['S']:.2f} {k['R']:.2f} {k['G']:.2f} {k['B']:.2f} {k['R']/max(k['B'],1e-3):.1f}")
