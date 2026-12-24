"""Train on rendered RGB and export for CPU OpenCV inference."""

import argparse, numpy as np, torch, time
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from vision import XY


def block(a, b, s):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Grid(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(3, 24, 2),
            block(24, 32, 1),
            block(32, 48, 2),
            block(48, 48, 1),
            block(48, 64, 2),
            block(64, 80, 1),
            block(80, 96, 2),
            block(96, 96, 1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(96 * 36 + 2, 160), nn.SiLU(), nn.Linear(160, 18)
        )

    def forward(self, rgb, xy):
        return self.head(torch.cat((self.net(rgb), xy), 1))


def clocknet():
    return nn.Sequential(
        block(3, 16, 2),
        block(16, 24, 2),
        block(24, 32, 2),
        block(32, 48, 2),
        nn.Flatten(),
        nn.Linear(2400, 3),
    )


def aug(x):
    n = len(x)
    rand = lambda c: torch.rand(n, c, 1, 1, device=x.device)
    return (
        x.float() * (0.75 + 0.4 * rand(1) + 0.12 * rand(3)) / 255
        + (rand(1) - 0.5) * 0.045
        + torch.randn_like(x, dtype=torch.float) * 0.008
    ).clamp(0, 1)


def train(root, epochs):
    torch.manual_seed(55)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    data = [np.load(f) for f in sorted(root.glob("train*.npz"))]

    def get(k):
        return torch.from_numpy(np.concatenate([d[k] for d in data])).to(device)

    X = get("chips").reshape(-1, 96, 96, 3).permute(0, 3, 1, 2).contiguous()
    Y = get("labels").reshape(-1, 6).float()
    pos = torch.from_numpy(XY / 4).to(device)
    C = get("clock").permute(0, 3, 1, 2).contiguous()
    S = get("side").long()
    print("Training", len(C), "scenes on", device, flush=True)
    for name, model, n, batch, steps in [
        ("clock", clocknet(), len(C), 64, 40),
        ("grid", Grid(), len(X), 256, epochs),
    ]:
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            0.003,
            epochs=steps,
            steps_per_epoch=(n + batch - 1) // batch,
            pct_start=0.1,
        )
        for ep in range(steps):
            model.train()
            acc = []
            start = time.time()
            for i in torch.randperm(n, device=device).split(batch):
                opt.zero_grad(set_to_none=True)
                if name == "clock":
                    logits = model(aug(C[i]))
                    k = S[i]
                    loss = F.cross_entropy(logits, k)
                else:
                    y = model(aug(X[i]), pos[i % 64])
                    t = Y[i]
                    k = t[:, 0].long()
                    obj = (k > 0).float()
                    knight = ((k == 2) | (k == 8)).float()
                    logits = y[:, :13]
                    loss = (
                        F.cross_entropy(logits, k)
                        + ((y[:, 13:15] - t[:, 1:3]).square().sum(1) * obj).mean() * 2
                    )
                    loss += (
                        (y[:, 15:17] - t[:, 3:5]).square().sum(1) * knight
                    ).mean() * 6
                    loss += ((y[:, 17] - t[:, 5]).square() * obj).mean() * 0.15
                loss.backward()
                opt.step()
                sched.step()
                acc.append(
                    torch.stack([(logits.argmax(1) == k).float().mean(), loss.detach()])
                )
            print(
                name,
                ep,
                torch.stack(acc).mean(0).tolist(),
                round(time.time() - start, 2),
                flush=True,
            )
            if ep + 1 in (steps, steps // 2, 5):
                args = (X[:64].float(), pos) if name == "grid" else (C[:1].float(),)
                names = ["rgb", "xy"] if name == "grid" else ["rgb"]
                import inspect

                kw = (
                    {"dynamo": False}
                    if "dynamo" in inspect.signature(torch.onnx.export).parameters
                    else {}
                )
                torch.onnx.export(
                    model.eval(),
                    args,
                    "vision_" + name + ".onnx",
                    opset_version=15,
                    input_names=names,
                    **kw,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--epochs", type=int, default=35)
    a = p.parse_args()
    train(a.data, a.epochs)
