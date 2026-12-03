import subprocess, numpy as np
from PIL import Image
R='/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/'
W,H=216,384
cuts=[]
for line in open(R+'cut_list.txt').read().splitlines()[1:]:
    p=line.split('\t'); cuts.append((int(p[0]),float(p[1]),float(p[2])))
def fr(t):
    p=subprocess.run(['ffmpeg','-v','error','-ss',f'{t:.3f}','-i',R+'reel.mp4','-frames:v','1','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)
    return np.frombuffer(p.stdout,np.uint8).reshape(H,W).astype(float)
def best(a,b):
    # find scale s and shift so that b ~ zoom(a,s) ; evaluate on center crop
    res=[]
    cy,cx=H//2,W//2; h,w=int(H*0.6)//2,int(W*0.6)//2
    B=b[cy-h:cy+h,cx-w:cx+w]
    for s in np.arange(0.90,1.16,0.01):
        im=Image.fromarray(a.astype(np.uint8)).resize((int(W*s),int(H*s)),Image.BILINEAR)
        A=np.asarray(im).astype(float); oy,ox=(A.shape[0]-H)//2,(A.shape[1]-W)//2
        for dy in range(-12,13,3):
          for dx in range(-12,13,3):
            y0=oy+cy-h+dy; x0=ox+cx-w+dx
            if y0<0 or x0<0 or y0+2*h>A.shape[0] or x0+2*w>A.shape[1]: continue
            C=A[y0:y0+2*h,x0:x0+2*w]
            res.append((np.abs(C-B).mean(),s,dx,dy))
    return min(res)
print('shot start  end   dur  scale  dx dy err')
for n,s,e in cuts:
    if e-s<0.7: continue
    a=fr(s+0.08); b=fr(e-0.12)
    err,sc,dx,dy=best(a,b)
    tag='PUSH-IN' if sc>1.03 else ('PULL-OUT' if sc<0.97 else ('PAN/DRIFT' if abs(dx)>=6 or abs(dy)>=6 else 'static'))
    print(f'{n:3d} {s:6.2f} {e:6.2f} {e-s:5.2f} {sc:5.2f} {dx:3d} {dy:3d} {err:5.1f} {tag}')
