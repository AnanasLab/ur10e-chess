"""Offline diagnostic. Pose templates are always from the other knight of the same colour."""
from audit import *
import sys
sys.path[:0]=[str(ROOT/'perception3'),str(ROOT/'live')]
from data import project
from recorded_views import calibrated_view
from knight_heading import contour_samples,head_vertices
from scenes import pose
from functools import lru_cache

def source_id(s):
    return next(name for name,ids in {'g1':[3,26],'b1':[15,29,35,37],'b8':[10,38,42,49],'g8':[8,12,16,46,48]}.items() if s['ply'] in ids)
@lru_cache(None)
def get(uid,mode):
    s=next(z for z in rows if z['id']==uid)
    v,rgb=calibrated_view("wrist",cv.imread(str(D/'frames'/(uid+'_'+mode+'.jpg'))))
    v['T_world_cam']=np.array(s['T'])
    return v,rgb

def get_features(s,mode):
    cam,rgb=get(s['id'],mode)
    B=np.array(s['B'])
    # Use the requested square centre, never the angle or the refined centre.
    center=project(cam,B,[[*s['xy'],.048]])[0]
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    tile=cv.getRectSubPix(gray,(83,83),tuple(center)).astype(np.float32)
    tile=cv.GaussianBlur(tile,(3,3),.65)
    h=tile-cv.GaussianBlur(tile,(0,0),3)
    norm=np.sqrt(cv.GaussianBlur(h*h,(0,0),3)+4)
    return h/norm

def align(s,mode):
    img=get_features(s,mode)
    angles=np.arange(-180,180,2)
    all_scores=[]
    for t in rows:
        if not t.get('job') or t['job']['symbol']!=s['job']['symbol'] or source_id(t)==source_id(s):continue
        origin=refs(t)[0]
        template=get_features(t,'view')
        preds=[]
        for a in angles:
            mat=cv.getRotationMatrix2D((41.,41.),float(a-origin),1)
            mat[:,2]-=22
            chip=cv.warpAffine(template,mat,(39,39))
            score=cv.matchTemplate(img[13:70,13:70],chip,cv.TM_CCOEFF_NORMED)
            preds.append(score)
        all_scores.append(np.max(preds,axis=(1,2)))
    avg=np.mean(all_scores,axis=0)
    k=int(avg.argmax())
    return float(angles[k]),float(avg[k]),float(avg[k]-avg[(k+90)%180])

def score_cad(s,mode,xy,network):
    v,rgb=get(s['id'],mode);B=np.array(s['B'])
    center=project(v,B,[[*xy,.048]])[0]
    low=np.rint(center-76).astype(int)
    u,w=low
    gray=cv.cvtColor(rgb[w:w+152,u:u+152],cv.COLOR_RGB2GRAY)
    gray=cv.createCLAHE(clipLimit=2., tileGridSize=(3,3)).apply(gray)
    edges=cv.Canny(cv.GaussianBlur(gray,(3,3),.7),26,68)
    dist=cv.distanceTransform(255-edges,cv.DIST_L2,5)
    offsets=np.mgrid[-6:7,-6:7].reshape(2,-1).T
    penalty=.035*np.linalg.norm(offsets,axis=1)
    def score(d):
        uv=project(v,B@pose(*xy,a=np.deg2rad(d)),head_vertices())
        hull=cv.convexHull((uv-low).astype(np.float32))[:,0]
        sample=(contour_samples(hull)[None]+offsets[:,None]).astype('f')
        cost=np.minimum(cv.remap(dist,sample,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE),5.).mean(axis=1)+penalty
        k=cost.argmin()
        return cost[k],offsets[k],hull+low+offsets[k]
    from functools import lru_cache
    cost=lru_cache(None)(score)
    def find(prior):
        def combo(a):return cost(a)[0]+(.18*(1-np.cos(np.deg2rad(a-prior))) if prior is not None else 0)
        coarse=min(range(-180,180,5),key=combo)
        return min(range(coarse-4,coarse+5),key=combo)
    z=np.rint(np.degrees(s['view']['yaw'])).astype(int)
    a=int(round(refs(s)[0]))
    def item(h):
        c,o,hull=cost(h)
        return dict(theta=h,cost=float(c),shift=o.tolist(),hull=hull.tolist())
    return dict(noprior=item(find(None)),replay=item(find(network)),recorded=item(int(z)),manual=item(a),reverse=item(a+180))

def main():
    cv.setNumThreads(1)
    data=[]
    for o in map(json.loads,(D/'replay.jsonl').read_text().splitlines()):
        s=next(r for r in rows if r['id']==o['id'])
        if 'job' not in s:continue
        if not o['readings']:continue
        r=o['readings'][0]
        a,b,c=refs(s)
        z=np.degrees(s['view']['yaw']);g=s['axis']
        guess,sim,margin=align(s,o['frame'])
        cad=score_cad(s,o['frame'],r['pos'],r['network'])
        assert abs(wrap(cad['replay']['theta']-r['cad'],360))<.01
        vals=dict(id=s['id'],mode=o['frame'],knight=source_id(s),ref=a,det=z,net=r['network'],cad=r['cad'],edges=cad['noprior']['theta'],guess=guess,sim=sim,margin=margin,refpre=b,refheld=c)
        if o['frame']=='view':
            logged=score_cad(s,'view',[s['view']['x'],s['view']['y']],r['network'])
            vals.update(cost=logged)
            print(s['id'],np.round([a,z,r['network'],r['cad'],cad['noprior']['theta'],guess,wrap(guess-a),sim,margin],2))
        data.append(vals)
    (D/'experiments.json').write_text(json.dumps(data))
    for group in ('view','rest'):
        x=[v for v in data if (v['mode']=='view')==(group=='view')]
        for method in ('det','net','cad','edges','guess'):
            if method=='det' and group!='view':continue
            u=np.array([v[method]-v['ref'] for v in x])
            y=np.abs(wrap(u))
            print(group,method,len(y),np.round([np.mean(y),np.median(y),max(y)],2),sum(y>10),sum(abs(wrap(u,360))>90))
if __name__=='__main__':main()
