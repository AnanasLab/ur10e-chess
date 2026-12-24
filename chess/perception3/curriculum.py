"""First supervised epochs use the first committed scenes; their checkpoint initializes the full run."""
from pathlib import Path
import sys,os,subprocess,time,threading
from label_batches import prepare
from scenes import ROOT
def run(base):
    base=base.resolve();ms=sorted(base.glob('batch-*.jsonl.gz'));assert len(ms)==100
    warm=base/'warm';warm.mkdir(exist_ok=True)
    # The independent CPU worker prepares all remaining layouts in parallel.
    try:
        prepare(base,ms[:3],warm/'data',2)
        ck=warm/'A/checkpoint_best_total.pth'
        if not ck.exists():
            from rfdetr import RFDETRSeg2XLarge
            import torch
            assert '5090' in torch.cuda.get_device_name()
            weight=base/'model-cache/rf-detr-seg-xxlarge.pt'
            kw={'pretrain_weights':str(weight)} if weight.is_file() else {}
            m=RFDETRSeg2XLarge(gradient_checkpointing=True,**kw)
            print('Starting supervised warm-up A',str(warm),flush=True)
            m.train(dataset_dir=str(warm/'data'),output_dir=str(warm/'A'),epochs=2,batch_size=2,grad_accum_steps=4,num_workers=2,tensorboard=False)
        (warm/'complete').touch()
    except BaseException as exc:
        import traceback
        (warm/'A-failed.txt').write_text(traceback.format_exc())
        raise
if __name__=='__main__':run(Path(sys.argv[1]))

