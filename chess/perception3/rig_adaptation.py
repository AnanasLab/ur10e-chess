"""Adapt the trained cascade to physically articulated close views without reusing test layouts."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys


def manifests(experiment):
    out = experiment / "rig-adapt"
    out.mkdir(exist_ok=True)
    jobs_by_block = {}
    unique = set()
    for source in sorted(experiment.glob("batch-*.jsonl.gz")):
        with gzip.open(source, "rt") as stream:
            for job in map(json.loads, stream):
                scene, view = job["scene"], job["view"]
                # Include all pregrasp views and all six views of every fifth group.
                if scene % 10 == 1 or (view != "close" and scene // 10 % 5 != 0):
                    continue
                key = (scene, view)
                if key in unique:
                    raise ValueError(f"Duplicate render {key}")
                unique.add(key)
                job["arm_render"] = "calibrated_link_poses"
                job["output"] = str(out / "frames" / Path(job["output"]).name)
                jobs_by_block.setdefault(scene // 50, []).append(job)
    validation = sum(scene % 10 == 0 for scene, _ in unique)
    counts = {"train_frames": len(unique) - validation, "valid_frames": validation,
              "close_views": sum(view == "close" for _, view in unique)}
    if counts != {"train_frames": 1600, "valid_frames": 200, "close_views": 900}:
        raise ValueError(f"Unexpected split {counts}")
    for block, jobs in sorted(jobs_by_block.items()):
        dest = out / f"batch-{block:05}.jsonl.gz"
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as stream:
                for job in jobs:
                    print(json.dumps(job, separators=(",", ":")), file=stream)
            tmp.replace(dest)
    (out / "sampling.json").write_text(json.dumps(counts))
    return out


def learn(experiment):
    from rfdetr import RFDETRSeg2XLarge
    from rfdetr.detr import RFDETR
    import torch
    from train import mine

    root = experiment / "rig-adapt"
    data = root / "dataset"
    weights = root / "weights"
    weights.mkdir(exist_ok=True)
    parent = experiment / "weights"
    if not (data / "complete").exists() or not (parent / "complete").exists():
        raise RuntimeError("Corrected data and the parent checkpoint must both be complete")
    if not (weights / "A/checkpoint_best_total.pth").exists():
        model = RFDETRSeg2XLarge(gradient_checkpointing=True, num_classes=17,
                                 pretrain_weights=str(parent / "A/checkpoint_best_total.pth"))
        model.train(dataset_dir=str(data), output_dir=str(weights / "A"), epochs=2,
                    batch_size=3, grad_accum_steps=5, lr=2e-5, num_workers=4, tensorboard=False)
        del model
        torch.cuda.empty_cache()
    proposals = weights / "proposals"
    if not (weights / "proposals-complete").exists():
        detector = RFDETR.from_checkpoint(str(weights / "A/checkpoint_best_total.pth"))
        mine(data, detector, proposals)
        del detector
        torch.cuda.empty_cache()
        (weights / "proposals-complete").touch()
    if not (weights / "complete").exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("refiner.py")), str(data),
                        str(weights), "--epochs", "2", "--lr", "0.00004", "--resume",
                        str(parent / "B.pt"), "--pred", str(proposals)], check=True)
        (weights / "complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["render", "label", "learn"])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--blender")
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    if args.action == "render":
        from render_queue import run
        if not args.blender:
            parser.error("Pass --blender for rendering")
        run(manifests(experiment), args.blender, 8)
    elif args.action == "label":
        from label_batches import prepare
        root = experiment / "rig-adapt"
        batches = sorted(root.glob("batch-*.jsonl.gz"))
        if len(batches) != 20:
            raise ValueError(f"Expected 20 manifests, found {len(batches)}")
        prepare(root, batches, root / "dataset", workers=3)
    else:
        learn(experiment)
