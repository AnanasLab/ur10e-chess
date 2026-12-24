"""Inspect a detected disk and its projected top, compensating for parallax.

The second patch follows the camera ray at 50 mm height. Random quarter turns
and reflections rotate the target direction too. No square or colour priors.
"""

import cv2, numpy as np, json
from functools import lru_cache
from pathlib import Path
import vision as v

L = json.loads((v.HERE / "layout.json").read_text())
eye = (np.linalg.inv(L["board"]) @ np.array(L["camera"]["T"]))[:3, 3]
pitch = np.array(json.loads((v.HERE / "vision_cal.json").read_text())["pitch"])


def detail(chip, i, delta):
    p = v.XY[i] + delta
    shift = (p - eye[:2] / pitch) * (0.050 / (eye[2] - 0.050))
    g = cv2.cvtColor(chip, cv2.COLOR_RGB2GRAY)
    # Highlight local contours of the black plastic, even in a bright square.
    contrast = cv2.createCLAHE(clipLimit=4, tileGridSize=(4, 4)).apply(g)
    texture = cv2.addWeighted(
        contrast, 2.4, cv2.GaussianBlur(contrast, (0, 0), 3), -2.4, 128
    )
    both = cv2.merge([g, texture])

    def crop(d):
        center = tuple(np.float32([47.5, 47.5]) + np.float32(d * [64, -64]))
        return cv2.warpAffine(
            both,
            np.float32([[1, 0, 31.5 - center[0]], [0, 1, 31.5 - center[1]]]),
            (64, 64),
            borderMode=cv2.BORDER_REPLICATE,
        )

    return np.concatenate([crop(delta), crop(delta + shift)], 2)


@lru_cache
def net():
    return cv2.dnn.readNetFromONNX(str(v.HERE / "vision_detail.onnx"))


def scores(chips, out):
    names = list(out)
    if not names:
        return {}
    samples = []
    for key in names:
        i = v.NAMES.index(key)
        o = out[key]
        samples.append(
            detail(chips[i], i, np.array([o["x"], o["y"]]) / pitch - v.XY[i])
        )
    x = np.stack(samples).transpose(0, 3, 1, 2).astype("f") / 255
    a = []
    for k in range(4):
        net().setInput(np.ascontiguousarray(np.rot90(x, k, (2, 3))))
        y = net().forward()
        z = (y[:, 6] + 1j * y[:, 7]) * (-1j) ** k
        a.append(np.c_[v.prob(y[:, :6]), z.real, z.imag])
    return dict(zip(names, np.mean(a, axis=0)))


def train(src, epochs):
    import torch, torch.nn as nn, torch.nn.functional as F
    from vision_train import block

    cv2.setNumThreads(1)
    torch.manual_seed(814)
    r = np.random.default_rng(814)
    X = []
    Y = []
    for f in sorted(src.glob("train*.npz")):
        with np.load(f) as d:
            for chips, labels in zip(d["chips"], d["labels"]):
                for i, (k, x, y, c, s, _) in enumerate(labels):
                    if k == 0:
                        continue
                    delta = np.array([x, y]) / 10 + r.normal(0, 0.012, 2)
                    X.append(detail(chips[i], i, delta))
                    Y.append([(int(k) - 1) % 6, c, s])
    x = torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).contiguous().cuda()
    y = torch.tensor(Y, dtype=torch.float, device="cuda")
    model = nn.Sequential(
        block(4, 24, 1),
        block(24, 32, 2),
        block(32, 32, 1),
        block(32, 48, 2),
        block(48, 48, 1),
        block(48, 64, 2),
        block(64, 64, 1),
        block(64, 96, 2),
        nn.Flatten(),
        nn.Linear(1536, 96),
        nn.SiLU(),
        nn.Linear(96, 8),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, epochs=epochs, steps_per_epoch=(len(x) + 191) // 192
    )
    print("detail", len(x), flush=True)
    for ep in range(epochs):
        model.train()
        stat = []
        for i in torch.randperm(len(x), device="cuda").split(192):
            t = y[i].clone()
            k = int(r.integers(4))
            a = torch.rot90(x[i], k, (2, 3)).float() / 255
            for _ in range(k):
                t[:, 1:] = torch.stack((-t[:, 2], t[:, 1]), 1)
            if r.random() < 0.5:
                a = a.flip(3)
                t[:, 1] *= -1
            a = a.roll(tuple(r.integers(-1, 2, 2).tolist()), (2, 3))
            a = (
                a * r.uniform(0.8, 1.15)
                + r.uniform(-0.05, 0.05)
                + torch.randn_like(a) * 0.009
            ).clamp(0, 1)
            p = model(a)
            label = t[:, 0].long()
            loss = (
                F.cross_entropy(p[:, :6], label)
                + 4 * ((p[:, 6:] - t[:, 1:]).square().sum(1) * (label == 1)).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            stat.append(
                torch.stack(
                    [loss.detach(), (p[:, :6].argmax(1) == label).float().mean()]
                )
            )
        print(ep, torch.stack(stat).mean(0).tolist(), flush=True)
        if ep + 1 in (epochs // 2, epochs):
            torch.onnx.export(
                model.eval(),
                x[:2].float(),
                "vision_detail.onnx",
                input_names=["x"],
                output_names=["y"],
                dynamic_axes={"x": {0: "n"}, "y": {0: "n"}},
                opset_version=15,
                dynamo=False,
            )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--epochs", type=int, default=32)
    train(**vars(p.parse_args()))
