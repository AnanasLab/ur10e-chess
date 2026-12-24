import numpy as np
import cv2
from data import project

def heading(image,cam,board,xy,prior,mask=None):
    # A centred wrist image puts the round foot behind the head. Integrate
    # edge contrast along the head in a metric patch at its actual height.
    points=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],np.float32)
    source=project(cam,board,np.c_[points*.017+xy,np.full(4,.048)])
    H=cv2.getPerspectiveTransform(source.astype('f'),points*34+34)
    chip=cv2.warpPerspective(image,H,(69,69),flags=cv2.INTER_CUBIC)
    gray=cv2.GaussianBlur(cv2.cvtColor(chip,cv2.COLOR_RGB2GRAY).astype('f'),(3,3),.75)
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    a=np.deg2rad(np.arange(-90,90))+prior
    x,y=np.mgrid[-19:20,-16:17]
    c=np.cos(a)[:,None,None].astype('f')
    s=np.sin(a)[:,None,None].astype('f')
    def score(data):
        coords=np.stack([34+c*x-s*y,34+s*x+c*y],axis=-1).astype('f')
        return cv2.remap(data,coords.reshape(-1,len(y.T),2),None,cv2.INTER_LINEAR).reshape(len(a),len(x),-1)
    proj=(-s*score(dx)+c*score(dy)).mean(1)
    return float(a[np.square(proj).sum(1).argmax()])
