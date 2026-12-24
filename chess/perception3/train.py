"""Train A, mine its real proposals on synthetic RGB, then train B."""

from pathlib import Path
import argparse, json, subprocess, sys
import cv2, numpy as np, torch
from data import tf, project, CORNERS, table_crops


def proposals(model, im, meta):
    h, w = im.shape[:2]
    cfg = {**meta, "size": [w, h]}
    transforms = [tf.square_crop([[0, 0], [w - 1, h - 1]], 768, 0)]
    B = np.asarray(meta["T_world_board"])
    uv = project(cfg, B, CORNERS)
    high = project(cfg, B, CORNERS + [0, 0, 0.098])
    if uv is not None and meta["view"] in ("aligned", "left", "right", "shoulder_down"):
        transforms.append(
            tf.board_crop(uv)
            if meta["view"] == "aligned"
            else tf.square_crop(
                np.vstack([uv, high]) if high is not None else uv, 768, 0.06
            )
        )
    if meta["view"] == "shoulder_down":
        transforms.extend(M for _, M in table_crops(cfg, B))
    for M in transforms:
        chip = cv2.warpPerspective(im, M, (768, 768), borderValue=(114, 114, 114))
        obj = model.predict(chip, threshold=0.2)
        if isinstance(obj, list):
            obj = obj[0]
        for k, m in zip(
            obj.data["class_name"], obj.mask if obj.mask is not None else []
        ):
            if k in ["clock", *list("PNBRQKpnbrqk")]:
                yield (
                    k,
                    cv2.warpPerspective(
                        m.astype("uint8"),
                        np.linalg.inv(M),
                        (w, h),
                        flags=cv2.INTER_NEAREST,
                    ),
                )


def mine(data, model, out):
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((data / "raw").glob("*.json")):
        meta = json.loads(f.read_text())
        if meta["split"] != "train":
            continue
        im = cv2.imread(str(f.with_suffix(".jpg")))[:, :, ::-1]
        ids = cv2.imread(str(f.with_name(f.stem + "-id.png")), 0)
        h, w = ids.shape
        rows = []
        for i, (k, m) in enumerate(proposals(model, im, meta)):
            a, b, c, d = cv2.boundingRect(m)
            if not c * d:
                continue
            overlap = np.bincount(ids[m > 0], minlength=256)
            area = m.sum()
            choices = [
                (overlap[int(n)] / max(1, area + o["area"] - overlap[int(n)]), int(n))
                for n, o in meta["objects"].items()
                if o["name"] in ["clock", *list("PNBRQKpnbrqk")]
            ]
            iou, n = max(choices, default=(0, 0))
            if 0.1 < iou < 0.35:
                continue
            fname = f"{f.stem}-{i}.png"
            cv2.imwrite(str(out / fname), m[b:b+d, a:a+c] * 255)
            rows.append(
                dict(
                    box=[a, b, a + c, b + d],
                    target=n if iou >= 0.35 else None,
                    mask=fname,
                )
            )
        (out / (f.stem + ".json")).write_text(json.dumps(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--b-epochs", type=int, default=18)
    a = p.parse_args()
    if not torch.cuda.is_available() or "5090" not in torch.cuda.get_device_name():
        raise RuntimeError("Requested RTX 5090 unavailable")
    from rfdetr import RFDETRSeg2XLarge
    from rfdetr.detr import RFDETR

    w = a.out.resolve()
    w.mkdir(parents=True, exist_ok=True)
    ck = w / "A/checkpoint_best_total.pth"
    if not ck.exists():
        warm=w.parent/'warm/A/checkpoint_best_total.pth'
        prior_a=2 if warm.is_file() else 0
        if (w.parent/'midA/complete').exists():
            warm=w.parent/'midA/A/checkpoint_best_total.pth'
            prior_a=6
        cached=w.parent/'model-cache/rf-detr-seg-xxlarge.pt'
        init=warm if warm.is_file() else cached
        model = RFDETRSeg2XLarge(gradient_checkpointing=True,**({'pretrain_weights':str(init)} if init.is_file() else {}),**({'num_classes':17} if init==warm else {}))
        model.train(
            dataset_dir=str(a.data.resolve()),
            output_dir=str(w / "A"),
            epochs=max(1,a.epochs-prior_a),
            batch_size=a.batch,
            grad_accum_steps=max(1,round(16/a.batch)),
            lr=1e-4,
            num_workers=4,
            tensorboard=False,
        )
        del model
        torch.cuda.empty_cache()
    model = RFDETR.from_checkpoint(str(ck))
    mine(a.data, model, w / "proposals")
    del model
    torch.cuda.empty_cache()
    warm_b=w.parent/'warm/B/B.pt'
    prior_epochs=2 if warm_b.exists() else 0
    if (w.parent/'middle/complete').exists():
        warm_b=w.parent/'middle/B.pt'
        prior_epochs=6
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("refiner.py")),
            str(a.data),
            str(w),
            "--epochs",
            str(max(1,a.b_epochs-prior_epochs)),
            "--pred",
            str(w / "proposals"),
        ]+(['--resume',str(warm_b)] if warm_b.is_file() else []),
        check=True,
    )
