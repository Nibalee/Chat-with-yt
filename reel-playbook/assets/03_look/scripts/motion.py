import subprocess, numpy as np
R='/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/'
W,H=270,480
def grab(s,d):
    p=subprocess.run(['ffmpeg','-v','error','-ss',str(s),'-t',str(d),'-i',R+'reel.mp4','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)
    return np.frombuffer(p.stdout,np.uint8).reshape(-1,H,W).astype(float)
for s,d,lab in [(0.0,0.6,'wide open'),(2.4,2.2,'profile CU'),(9.6,1.5,'UI thinking'),(16.5,2.0,'face CU'),(34.2,3.5,'wide 34-37'),(41,3.5,'red eye'),(61.2,2.0,'face 61'),(67.2,1.4,'mug reach'),(80,1.8,'amber wide'),(82.1,1.6,'amber face'),(85,1.4,'fly'),(92.2,3.6,'upside face'),(96,2.6,'chair'),(108.4,8.4,'wall crack/megan'),(117.0,0.9,'ceiling')]:
    f=grab(s,d); df=np.abs(np.diff(f,axis=0)).mean((1,2))
    zeros=(df<0.15).mean()
    # global motion proxy: mean |diff| ; held-frame ratio
    print(f'{lab:14s} n={len(df):3d} meanDiff={df.mean():.2f} med={np.median(df):.2f} held<0.15={zeros:.2f}  seq=',' '.join(f'{x:.1f}' for x in df[:16]))
