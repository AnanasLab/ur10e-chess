import json,numpy as np,cv2,sys
from pathlib import Path
src=Path.home()/'chess-play'/'current'/'live'
sys.path.insert(0,str(src))
from camera_rig import DEVICES,CALIBRATIONS
samples=json.load(open('samples.json'));plots=[]
for s in samples:
 frames=[]
 for n in ('left','right'):
  v=CALIBRATIONS[n]
  p=Path.home()/'chess-recordings'/s['video']/(v['device']['stream']+'.mp4')
  cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
  cap.set(1,round((s['image_time']-.1)*15))
  ok,im=cap.read();cap.release()
  im=cv2.rotate(im,cv2.ROTATE_180)
  B=np.array(s['B'])
  M=np.linalg.solve(v['T'],B)
  uv=cv2.projectPoints(np.array([[*s['xy'],.042]]),cv2.Rodrigues(M[:3,:3])[0],M[:3,3],np.array(v['K']),np.array(v['D']))[0][0,0]
  x,y=np.rint(uv).astype(int)
  patch=cv2.resize(im[y-33:y+33,x-46:x+46],(276,198),interpolation=cv2.INTER_CUBIC)
  cv2.putText(patch,s['id']+' '+n,(5,18),0,.5,(0,120,255),1)
  frames.append(patch)
 plots.append(np.hstack(frames))
cv2.imwrite('other.jpg',np.vstack([np.hstack(plots[i:i+2]) for i in range(0,len(plots),2)]),[1,95])
