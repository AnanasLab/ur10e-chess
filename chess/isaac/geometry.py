"""Measured set geometry in SI units. The same transform is applied to RGB and PhysX."""
import numpy as np

# Physical upper bound across cheeks, from the operator. Keep stem and round foot.
HEAD_SPAN = .010
OLD_SPAN = .01228  # widest transverse support of the old head hulls
COLLAR = .01935
HEAD = .03769


def reshape_head(vertices):
    v=np.array(vertices,copy=True)
    t=np.clip((v[:,2]-COLLAR)/(HEAD-COLLAR),0,1)
    scale=1+(HEAD_SPAN/OLD_SPAN-1)*t
    if v.shape[1]>=6:
        # Inverse transpose of the local stretch, including the neck taper.
        dy=np.where((t>0)&(t<1),(HEAD_SPAN/OLD_SPAN-1)/(HEAD-COLLAR),0)*v[:,1]
        v[:,4]/=scale
        v[:,5]-=v[:,4]*dy
        v[:,3:6]/=np.maximum(1e-8,np.linalg.norm(v[:,3:6],axis=1,keepdims=True))
    v[:,1]*=scale
    return v
