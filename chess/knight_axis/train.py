"""Train on synthetic crops only, select checkpoints by synthetic validation MAE."""
from model import *
import argparse,time,json

def aug(x,t):
    n=len(x)
    def rand():return torch.rand(n,device=x.device)
    def field():return rand()[:,None,None,None]
    a=rand()*2*math.pi; mirror=2*(rand()>.5).float()-1
    dx,dy=(rand()-.5)*10,(rand()-.5)*10
    g=grids(a,mirror,.91+.18*rand(),dx,dy)
    y=F.grid_sample(x,g,align_corners=False)
    blur=F.avg_pool2d(y,5,1,2)
    y=y+(field()*1.25-.3)*(blur-y)
    y=(y/255).clamp(0,1)**(.72+.7*field())*(185+field()*115)+field()*18-8
    y+=torch.randn_like(y)*(field()*3)
    target=2*(mirror*t+a)
    return y.clamp(0,255),torch.stack([torch.cos(target),torch.sin(target)],1)

def train(dset,steps,seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    data=np.load(dset+'.npz',allow_pickle=False)
    dev='cuda'
    X=torch.tensor(data['x'],dtype=torch.float32,device=dev)[:,None]
    Y=torch.tensor(data['theta'],dtype=torch.float32,device=dev)
    parts=data['split']
    x,t=X[parts=='train'],Y[parts=='train']
    vx,vt=X[parts=='valid'],Y[parts=='valid']
    print('dataset',dset,x.shape,vx.shape,torch.cuda.get_device_name())
    model=AxisNet().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True,weight_decay=.008)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0025,total_steps=steps,pct_start=.1)
    ops=bank(dev,4)
    t0=time.monotonic()
    best=1e6
    track=[]
    for it in range(1,steps+1):
        ids=torch.randint(len(x),(192,),device=dev)
        z,y=aug(x[ids],t[ids])
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=model(z)
            loss=(p.float()-y).square().sum(1).mean()
        loss.backward()
        opt.step()
        sched.step()
        if it%200==0 or it==steps:
            model.eval()
            with torch.inference_mode():
                out=torch.cat([predict(model,v,ops)[0] for v in vx.split(64)])
                err=((out-vt+math.pi/2)%math.pi-math.pi/2).abs().rad2deg()
                score=err.mean().item()
                if score<best:
                    best=score
                    torch.save(model.state_dict(),dset+'.pt')
                track.append(dict(step=it,mae=score,p95=err.quantile(.95).item(),elapsed=time.monotonic()-t0))
                print(it,*[round(f,3) for f in (loss.item(),score,track[-1]['p95'],track[-1]['elapsed'])])
            model.train()
    with open(dset+'-train.json','w') as f:json.dump(dict(trace=track,steps=steps,seed=seed,params=sum(p.numel() for p in model.parameters())),f)
    model.load_state_dict(torch.load(dset+'.pt',weights_only=True))
    model.eval()
    with torch.inference_mode():
        out=torch.cat([predict(model,v,bank(dev))[0] for v in X[parts=='test'].split(32)])
        err=((out-Y[parts=='test']+math.pi/2)%math.pi-math.pi/2).abs().rad2deg()
        print('synth test',len(err),err.mean().item(),err.quantile(.95).item())
        np.save(dset+'-test.npy',err.cpu().numpy())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('dset')
    a.add_argument('--steps',type=int,default=3000)
    a.add_argument('--seed',type=int,default=1213)
    train(**vars(a.parse_args()))
