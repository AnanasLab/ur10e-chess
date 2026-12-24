from pathlib import Path
import cv2 as cv,numpy as np,json
out=Path('seq');out.mkdir(exist_ok=True)
for s in json.load(open('samples.json')):
 if not s.get('job'):continue
 frames=[]
 cap=cv.VideoCapture(str(Path.home()/'chess-recordings'/s['video']/'wrist.mp4'),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
 initial=int(round(15*s['close']))-29;cap.set(1,initial)
 for i in range(-29,13):
    ok,im=cap.read()
    assert ok
    patch=im[400:700,524:824].copy()
    frames.append(patch)
 cap.release()
 cv.imwrite(str(out/(s['id']+'.jpg')),np.vstack([np.hstack(frames[k:k+7]) for k in range(0,len(frames),7)]),[1,95])
