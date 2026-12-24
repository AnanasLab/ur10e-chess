import numpy as np, cv2 as c,json,sys
def get(r,mode):
 path=f"frames/{r['id']}_{mode}.jpg"
 im=c.imread(path)
 if mode=='view':
  left,top=600,320;x=im[top:top+80,left:left+80]
 else:
  left,top=605,530;x=im[top:top+140,left:left+140]
 if r['job']['symbol']=='n':x=np.uint8(np.clip((x.astype('float32')/255)**.63*270,0,255))
 else:x=c.convertScaleAbs(x,alpha=1.65,beta=-145) if mode=='view' else c.convertScaleAbs(x,alpha=1.45,beta=-40)
 return x
def annotate(s,mode):
 crop=get(s,mode)
 factor=5 if mode=='view' else 3
 n=crop.shape[0]
 f=c.resize(crop,(factor*n,factor*n),interpolation=c.INTER_CUBIC)
 c.putText(f,s['id'],(5,30),0,.8,(0,100,255),2)
 for j in range(10,n,10):
  p=j*factor
  cv=(216,92,0) if j==n//2 else (0,160,40)
  c.putText(f,str(j),(p-9,15),0,.42,cv,1,c.LINE_AA)
  c.putText(f,str(j),(1,p+6),0,.42,cv,1,c.LINE_AA)
  c.line(f,(p,16),(p,23),cv,1)
  c.line(f,(22,p),(29,p),cv,1)
  for i in range(10,n,10): c.circle(f,(i*factor,p),1,cv,-1)
 return f
if __name__=='__main__':
 for mode in sys.argv[1:]:
  imgs=[annotate(s,mode) for s in json.load(open('samples.json')) if s.get('job')]
  for i,l in enumerate([imgs[:9],imgs[9:]]):
   c.imwrite(f'{mode}{i}.jpg',np.vstack([np.hstack(l[k:k+3]) for k in range(0,len(l),3)]),[1,96])
