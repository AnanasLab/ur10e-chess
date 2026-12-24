"""Fit the top contour of the head, independently of base parallax and segmentation of the stem."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from data import project
from scenes import pose
from pathlib import Path

@lru_cache(None)
def head_vertices():
    raw=np.fromfile(Path(__file__).resolve().parents[1]/"assets/n.stl",dtype="(4,3)f4,u2",offset=84)
    v=raw["f0"][:,1:].reshape(-1,3)
    v=v[v[:,2]>=.038].astype(float)
    v[:,1]*=.010/np.ptp(v[:,1])
    return v[ConvexHull(v).vertices]


def contour_samples(hull):
    edge = np.roll(hull, -1, axis=0) - hull
    length = np.linalg.norm(edge, axis=1)
    distances = np.r_[0., np.cumsum(length)]
    positions = (np.arange(100) + .5) * distances[-1] / 100
    index = np.searchsorted(distances[1:], positions)
    fraction = (positions-distances[index]) / length[index]
    return hull[index] + fraction[:, None] * edge[index]


def heading(image, cam, board, xy, prior, mask=None):
    cloud = head_vertices()
    centre=project(cam,board,[[*xy,.048]])
    if centre is None:return prior
    low=np.maximum(0,np.rint(centre[0]-76).astype(int))
    high=np.minimum(image.shape[1::-1],np.rint(centre[0]+76).astype(int))
    if np.min(high-low)<12:return prior
    gray=cv2.cvtColor(image[low[1]:high[1],low[0]:high[0]],cv2.COLOR_RGB2GRAY)
    gray=cv2.createCLAHE(clipLimit=2., tileGridSize=(3,3)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray,(3,3),.7),26,68)
    distances = cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    offsets=np.mgrid[-6:7,-6:7].reshape(2,-1).T
    penalty=.035*np.linalg.norm(offsets,axis=1)
    def score(angle):
        uv=project(cam,board@pose(*xy,a=angle),cloud)
        hull=cv2.convexHull((uv-low).astype(np.float32))[:,0]
        sample=(contour_samples(hull)[None]+offsets[:,None]).astype('f')
        dist=cv2.remap(distances,sample,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        cost=np.minimum(dist,5.).mean(axis=1)+penalty
        return float(cost.min())+.18*(1-np.cos(angle-prior))
    coarse=min(range(-180,180,5),key=lambda d:score(np.deg2rad(d)))
    return float(min(np.deg2rad(np.arange(coarse-4,coarse+5)),key=score))
