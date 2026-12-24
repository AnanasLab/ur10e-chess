"""Continue segmentation before the remainder of the renderer finishes."""
from pathlib import Path
import sys,os,subprocess,fcntl
from label_batches import prepare

def run(e):
    from rfdetr import RFDETRSeg2XLarge
    e=e.resolve();out=e/'midA';out.mkdir(exist_ok=True)
    lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    dataset=prepare(e,sorted(e.glob('batch-*.jsonl.gz'))[:20],e/'middle/data',4)
    if not (out/'complete').exists():
        model=RFDETRSeg2XLarge(gradient_checkpointing=True,num_classes=17,pretrain_weights=str(e/'warm/A/checkpoint_best_total.pth'))
        model.train(dataset_dir=str(dataset),output_dir=str(out/'A'),epochs=4,batch_size=3,grad_accum_steps=3,num_workers=4,tensorboard=False)
        (out/'complete').touch()
    if not (out/'B.pt').exists():(out/'B.pt').symlink_to(e/'middle/B.pt')
    subprocess.run([sys.executable,'perception3/evaluate_video.py',os.environ['CHESS_VIDEO_RUNS'],str(out),str(out/'real.json')],check=True)
    subprocess.run([sys.executable,'perception3/simulate6.py',str(e/'game6-midA'),'--weights',str(out),'--blender','/tmp/chess_vision_1210/variable/blender-4.5.3-linux-x64/blender','--render-cache',str(e/'game6-middle-scene')],check=True)
if __name__=='__main__':run(Path(sys.argv[1]))

