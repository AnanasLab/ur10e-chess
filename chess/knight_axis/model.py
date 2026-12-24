"""One calibrated wrist crop to an unoriented line in board coordinates. No motion code."""
import numpy as np
import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F
import math

def crop(gray,K,T_world_cam,B,xy):
    """Undistorted full resolution gray. Sample with +x right, +y up in board frame."""
    T=np.linalg.solve(T_world_cam,B)
    P=np.asarray(K)@T[:3]
    H=np.array([[.0005,0,xy[0]-.0005*55.5],[0,-.0005,xy[1]+.0005*55.5],[0,0,.048],[0,0,1]])
    return cv.warpPerspective(gray,P@H,(112,112),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)

def ker(size,sigma):
    v=torch.arange(size)-(size-1)/2.
    k=torch.exp(-.5*(v/sigma)**2)
    return torch.outer(k,k)[None,None]/k.sum()**2

class AxisNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('smooth',ker(5,.72))
        self.register_buffer('local',ker(15,2.7))
        layers=[]
        d=2
        for n in (16,32,48,64):
            layers.extend([nn.Conv2d(d,n,3,padding=1,bias=False),nn.BatchNorm2d(n),nn.SiLU(),
                           nn.Conv2d(n,n,3,padding=1,stride=2,bias=False),nn.BatchNorm2d(n),nn.SiLU()])
            d=n
        self.net=nn.Sequential(*layers,nn.Flatten(),nn.Linear(1024,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x):
        # x is [N,1,64,64], gray 0..255. Balance dark and light plastics.
        x=F.conv2d(x,self.smooth,padding=2)
        h=x-F.conv2d(x,self.local,padding=7)
        hi=h*(F.conv2d(h.square(),self.local,padding=7)+4).rsqrt()
        m=x[:,:,9:-9,9:-9].mean((2,3),keepdim=True)
        lo=((x-m)/(x[:,:,9:-9,9:-9].std((2,3),keepdim=True)+4)).clamp(-2,2)
        return self.net(torch.cat([lo,hi],1))

def grids(angles,mirror,scale=1.,dx=0.,dy=0.):
    """Sample source at R(-a) in physical (y-up) coordinates, optionally reflecting y first."""
    c,s=torch.cos(angles)*scale,torch.sin(angles)*scale
    z=c*0
    M=torch.stack([c,-s,z+dx,s*mirror,c*mirror,z+dy],1).view(-1,2,3)
    M[:,:,:2]*=64/112
    M[:,:,2]*=2/112
    return F.affine_grid(M,(len(angles),1,64,64),align_corners=False)

def bank(device,n=12):
    a=torch.arange(n,device=device).repeat(2)*2*math.pi/n
    flip=torch.ones_like(a); flip[n:]=-1
    return grids(a,flip),a,flip

def predict(net,x,ops):
    g,a,flip=ops
    n=len(x);k=len(a)
    chips=F.grid_sample(x.expand(-1,k,-1,-1).reshape(-1,1,112,112),g.repeat(n,1,1,1),align_corners=False)
    y=net(chips).float().view(n,k,2)
    u,v=y.unbind(-1)
    c,s=torch.cos(2*a),torch.sin(2*a)
    r=(u*c+v*s).mean(1)
    i=((v*c-u*s)*flip).mean(1)
    return torch.atan2(i,r)/2,torch.sqrt(r*r+i*i)

class Predictor:
    def __init__(self,path,device='cpu'):
        self.net=AxisNet()
        self.net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        self.device=device
        self.net.to(device).eval()
        self.ops=bank(device)
    @torch.inference_mode()
    def __call__(self,rgb,cam,B,xy):
        tile=crop(cv.cvtColor(rgb,cv.COLOR_RGB2GRAY),cam['K'],cam['T_world_cam'],B,xy)
        x=torch.tensor(tile,dtype=torch.float32,device=self.device)[None,None]
        return float(predict(self.net,x,self.ops)[0][0])
