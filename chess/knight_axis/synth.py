"""Synthetic top-down wrist crops. Analytic 2.5D plastic shapes, randomized material and glass highlights.
No photographs or textures are read. Dimensions in millimetres. Grayscale 0.5 mm/px at z=48mm.
"""
import cv2 as cv,numpy as np
from multiprocessing import Pool
cv.setNumThreads(1)
V,U=np.mgrid[0:112,0:112].astype('f')
U=(U-55.5)*.5
V=(55.5-V)*.5
def box(x,y,hx,hy,r):
    a=abs(x)-hx+r;b=abs(y)-hy+r
    return np.sqrt(np.maximum(a,0)**2+np.maximum(b,0)**2)+np.minimum(np.maximum(a,b),0)-r
def blur(m,sigma):
    return cv.GaussianBlur(m,(0,0),sigma)
def one(i):
    g=np.random.default_rng(i+616100)
    u=g.uniform
    a=u(-np.pi,np.pi)
    c=np.cos(a);s=np.sin(a)
    A=U*c+V*s; B=-U*s+V*c
    rng=u(-np.pi,np.pi)
    px=U*np.cos(rng)+V*np.sin(rng)+u(-7,7)
    py=V*np.cos(rng)-U*np.sin(rng)+u(-7,7)
    board=np.where((abs(px)<19)^(abs(py)<19)^(u()<.5),u(55,130),u(180,245)).astype('f')
    board+=blur(g.normal(0,12,px.shape).astype('f'),.72)
    # Optical centre is above the head. Allow off-axis views and slight tilt.
    ax,ay=u(-.06,.06,2)
    r=np.hypot(A-42*ax,B-42*ay)
    radius=u(12.6,15.2)
    base=r<radius
    z=np.where(base,5+5*np.clip((radius-r)*.28,0,1),0)
    z=np.maximum(z,np.where(np.hypot(A-30*ax,B-30*ay)<u(9.4,11.8),18.6-.08*r*r*.22,0))
    x=A/u(.9,1.08)+u(-1.0,1.0);y=B/u(.87,1.15)
    neck=np.hypot((x-18*ax)/10,(y-18*ay)/u(6,8))
    z=np.maximum(z,np.where(neck<1,26-4*neck**2-0.23*x,0))
    # Muzzle points along +x. Vary taper, eye relief, rounded ears, notch and mane.
    w=u(3,4.35);back=u(9.5,12.5);tip=u(12,15.4)
    head=box(x-(tip-back)/2,y,(back+tip)/2,w-np.clip(x/12,-1,1)*u(-.05,.8),u(1.7,3.8))
    cap=49-x*u(.12,.34)-.10*y*y
    z=np.maximum(z,np.where(head<0,cap-2*np.exp(np.minimum(0,head)*1.6),0))
    eye=np.hypot((x-u(-1,1))/u(2.2,3.7),y/u(4.5,5.9))
    z=np.maximum(z,np.where(eye<1,50-2.7*eye**2,0))
    ears=box(x+u(6.6,8.4),y,u(3.4,5.0),u(3.6,4.65),u(.55,2.4))
    groove=box(x+u(5.1,6.4),y,u(2.7,4.1),u(1.2,2.3),.6)
    d=np.maximum(ears,-groove)
    z=np.maximum(z,np.where(d<0,54.8-u(.25,2.4)*np.exp(np.minimum(0,d)*1.6),0))
    if u()<.64:
        z=np.maximum(z,np.where(groove<0,51.3-.16*y*y-.6*np.cos(x*2.7),0))
    z=blur(z.astype('f'),u(.55,1.3))
    # Diffuse, local self-shadowing and one or two specular sources.
    gy,gx=np.gradient(z)
    mag=1/np.sqrt(1+gx*gx+gy*gy)
    white=u()<.5
    sh=np.clip((blur(z,5)-z)/14,0,1)
    env=u(160,202) if white else u(5,25)
    relief=u(22,51) if white else u(2,14)
    col=env+relief*(.65*mag+.6*z/52-u(.3,1.1)*sh)
    for _ in range(2):
        sx,sy=u(-1,1,2)
        dot=np.maximum(0,(1+gx*sx+gy*sy)*mag/np.sqrt(1+sx*sx+sy*sy))
        col+=u(5,62)*dot**u(4,45)
    col+=u(-.4,.4)*U+u(-.4,.4)*V
    col+=blur(g.normal(0,3,U.shape).astype('f'),1)
    board=board*(1-.26*blur(base.astype('f'),5))
    pix=np.where(base|(head<0)|(ears<0),col,board)
    pix=blur(pix.astype('f'),u(.62,1.55))+g.normal(0,u(.35,2.6),U.shape)
    tile=np.uint8(np.clip(pix,0,255))
    if u()<.75:tile=cv.imdecode(cv.imencode('.jpg',tile,[1,int(u(80,99))])[1],0)
    return tile,a,white

if __name__=='__main__':
    with Pool(6) as pool:
        out=pool.map(one,range(6000),chunksize=48)
    tiles,theta,white=map(np.asarray,zip(*out))
    split=np.array(['train']*5000+['valid']*500+['test']*500)
    np.savez('central.npz',x=tiles,theta=theta,split=split,white=white)
    cv.imwrite('central.jpg',np.vstack([np.hstack([cv.resize(t,(180,180)) for t in tiles[i:i+5]]) for i in range(0,20,5)]))
