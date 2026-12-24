"""Train Ultralytics YOLOv8 on disk boxes after checkerboard rectification."""

from pathlib import Path
import numpy as np, cv2, argparse, json
from vision import XY, SYMS


def prepare(src, out):
    out = out.resolve()
    for split in ["train", "val"]:
        for k in ["images", "labels"]:
            (out / k / split).mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob(split + "*.npz")):
            d = np.load(f)
            for i, (chips, labels) in enumerate(zip(d["chips"], d["labels"])):
                img = (
                    chips[:, 16:80, 16:80]
                    .reshape(8, 8, 64, 64, 3)
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(512, 512, 3)
                )
                txt = []
                for xy, (k, x, y, _, __, size) in zip(XY, labels):
                    if k:
                        u, v = (xy + [x / 10, y / 10]) * [1 / 8, -1 / 8] + 0.5
                        w = size * 0.030 / (8 * 0.0444)
                        txt.append(f"{int(k) - 1} {u} {v} {w} {w}")
                stem = f.stem + f"_{i}"
                cv2.imwrite(
                    str(out / "images" / split / (stem + ".jpg")),
                    img[:, :, ::-1],
                    [1, 96],
                )
                (out / "labels" / split / (stem + ".txt")).write_text("\n".join(txt))
    (out / "data.yaml").write_text(
        json.dumps(
            dict(
                path=str(out),
                train="images/train",
                val="images/val",
                names=list(SYMS[1:]),
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", default="yolov8n.yaml")
    p.add_argument("--device", default="mps")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args()
    out = a.out.resolve()
    if a.prepare:
        prepare(a.src, out)
    from ultralytics import YOLO

    model = YOLO(a.weights)
    model.train(
        data=str(out / "data.yaml"),
        project=str(out),
        name="fit",
        imgsz=512,
        batch=16,
        epochs=a.epochs,
        device=a.device,
        workers=a.workers,
        mosaic=0,
        fliplr=0,
        scale=0.12,
        translate=0.025,
        hsv_h=0.008,
        hsv_s=0.18,
        hsv_v=0.18,
        plots=False,
        amp=False,
        seed=35,
    )
    YOLO(model.trainer.best).export(format="onnx", opset=12, simplify=False, imgsz=512)
