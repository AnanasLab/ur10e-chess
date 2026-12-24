"""Reach the cell centre or the nearest clear release point within the same cell."""
import numpy as np
import grasp_angles
from data import vertices

def options(action, B):
    yield from grasp_angles.options(action,B)
    job,seen,src,dst,z=action
    if z<0:return
    # Preserve the complete base on the requested square, including a castling offset.
    v=vertices('metric/'+job['symbol'].lower())
    base=v[v[:,2] <= v[:,2].min()+.002]
    radius=np.linalg.norm(base[:,:2],axis=1).max()
    pitch=np.array([.04423,.04454])
    dst=np.array(dst); centre=(np.rint(dst/pitch+3.5)-3.5)*pitch
    bound=pitch/2-radius
    for mm in range(1,int(np.ceil(np.linalg.norm(bound)*1000))+1):
        for angle in np.arange(12)*np.pi/6:
            shift=mm*.001*np.array([np.cos(angle),np.sin(angle)])
            trial=dst+shift
            if (abs(trial-centre)>bound).any():continue
            j=dict(job,dst=np.asarray(job['dst'])+B[:3,:2]@shift)
            yield from grasp_angles.options((j,seen,src,trial,z),B)

