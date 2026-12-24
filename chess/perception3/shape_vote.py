"""Compare the predicted type to the dimensions an instance subtends in independent RGB views."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
from data import vertices,project,SYMS
from scenes import pose
@lru_cache(None)
def cloud(k):
    v=vertices('metric/'+k)
    ids=np.unique(np.r_[np.arange(0,len(v),max(1,len(v)//500)),v.argmax(0),v.argmin(0)])
    return v[ids]
def iou(a,b):
    inter=np.prod(np.maximum(0,np.minimum(a[...,2:],b[2:])-np.maximum(a[...,:2],b[:2])),axis=-1)
    return inter/np.maximum(1,np.prod(a[...,2:]-a[...,:2],axis=-1)+np.prod(np.maximum(0,b[2:]-b[:2]))-inter)
def infer(pieces,views,B):
    squares=list(pieces)
    if not squares:return {}
    shape=np.zeros((len(squares),6));votes=np.zeros((len(squares),12));den=np.zeros(len(squares));pairs=[[] for _ in squares]
    for c,obs in views:
        if not obs:continue
        models=[]
        for s in squares:
            o=pieces[s];T=B@pose(o['x'],o['y'],o['z'],o['yaw'])
            boxes=[]
            for name in 'pnbrqk':
                uv=project(c,T,cloud(name))
                boxes.append(np.r_[uv.min(0),uv.max(0)] if uv is not None else [-1,-1,0,0])
            models.append(boxes)
        models=np.array(models); boxes=np.array([o['box'] for o in obs])
        scores=np.stack([iou(models,b).max(-1) for b in boxes],-1)
        row,col=linear_sum_assignment(-np.hstack([scores,np.full((len(squares),len(squares)),.2)]))
        for r,j in zip(row,col):
            if j>=len(obs):continue
            o=obs[j];box=boxes[j];m=models[r];full=np.asarray(o['full']);g=float(scores[r,j])
            # Fraction of a projected footprint. Visible pixels outside a candidate's
            # envelope contradict the candidate; occlusion can only remove observed pixels.
            scale=np.maximum(10,np.median(m[:,2:]-m[:,:2],axis=0)); outside=np.maximum(0,np.c_[m[:,:2]-box[:2],box[2:]-m[:,2:]])/np.tile(scale,2)
            amodal=np.abs(m-full)/np.tile(scale,2)
            cost=outside.max(1)+.25*np.minimum(amodal,1).mean(1)
            shape[r]+=g*cost;votes[r]+=g*np.log(np.maximum(.01,o['probs'][:12]));den[r]+=g
            pairs[r].append((c['camera'],o['name'],round(g,2)))
    result={}
    for i,s in enumerate(squares):
        if den[i]==0:continue
        # Report components separately so an effect on class accuracy can be tested.
        result[s]={'logvotes':(votes[i]/den[i]).tolist(),'geometry':np.tile(shape[i]/den[i],2).tolist(),'observations':pairs[i]}
    return result

