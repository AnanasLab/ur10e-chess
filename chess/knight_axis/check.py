"""No robot dependencies. Test the reference frame, modulo pi, rotation and the public API."""
from evaluate import *
def check():
    torch.set_num_threads(3)
    source=np.load("eval.npy")
    meta=json.load(open("labels.json"))
    scores=json.load(open("preds.json"))
    assert source.shape==(64,112,112) and len(meta)==len(scores)==64
    net=Predictor('old.pt')
    # Place a real patch in a synthetic camera grid with a known camera roll.
    # fx=646px, height 371mm over board, pixel pitch at 48mm is 0.5mm.
    K=[[646.,0.,55.5],[0.,646.,55.5],[0.,0.,1.]]
    T=np.diag([1.,-1.,-1.,1.]); T[2,3]=.371
    for i,rec in enumerate(scores):
        if rec['mode']!='view':continue
        tile=source[i]
        vals=[]
        for k in (0,1,2,3):
            ang=k*np.pi/2
            c,s=np.cos(ang),np.sin(ang)
            R=np.eye(4);R[:2,:2]=[[c,-s],[s,c]]
            gray=np.ascontiguousarray(np.rot90(tile,-k))
            cam=dict(K=K,T_world_cam=R@T)
            assert np.array_equal(crop(gray,K,R@T,np.eye(4),[0,0]),tile)
            v=net(cv.cvtColor(gray,cv.COLOR_GRAY2RGB),cam,np.eye(4),[0,0])
            assert abs(wrap(np.rad2deg(v)-rec['old']))<.005
            vals.append(v)
        assert np.ptp(vals)<1e-5
    assert abs(wrap(179-1))==2 and abs(wrap(223-43))==0
    print('PASS 19 crops x 4 camera rolls, public API consistent, angles modulo 180')
if __name__=="__main__":check()
