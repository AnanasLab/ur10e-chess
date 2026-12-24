"""Build square crops on the z=48mm plane. Metadata targets are never input channels."""
from pathlib import Path
import cv2 as cv,numpy as np,json
cv.setNumThreads(1)
root=Path.home()/'chess-perception-experiments/lightfit-v3-dec11/experiment'
def synthetic():
    tiles=[];names=[];theta=[];parts=[]
    for group in ('','rig-adapt'):
        for f in sorted((root/group/'dataset/raw').glob('*-close.json')):
            s=json.loads(f.read_text()); x=None
            K=np.array(s['K'])
            for k,o in s['objects'].items():
                if 'axis' not in o or not o.get('square') or o.get('visible_fraction',0)<.85: continue
                a,b=np.array(o['axis'])
                c=(a*16+b*10)/26
                if np.linalg.norm(c-K[:2,2])>200: continue
                if x is None:x=cv.imread(str(f.with_suffix('.jpg')),0)
                v=(b-a);scale=52/np.linalg.norm(v)
                M=np.eye(2,3)*scale; M[:,2]=55.5-scale*c
                tiles.append(cv.warpAffine(x,M,(112,112)))
                theta.append(np.arctan2(-v[1],v[0]))
                names.append(f'{group}/{f.stem}-{k}-{o["name"]}')
                parts.append(s['split'])
    np.savez_compressed('old.npz',x=np.array(tiles),theta=theta,name=names,split=parts)
    print(len(names),np.unique(parts,return_counts=True))
    thumb=[]
    for i in np.r_[0:10,-10:0]:
        tile=cv.resize(tiles[i],(202,202));thumb.append(tile)
    cv.imwrite('old.jpg',np.vstack([np.hstack(thumb[i:i+5]) for i in range(0,len(thumb),5)]))
if __name__=="__main__":synthetic()
