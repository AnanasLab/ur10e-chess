"""RGB + instance mask refiner. No robot/hardware dependencies."""

import argparse, json, functools, random
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from data import SYMS

CLS = list(SYMS) + ["clock", "background"]
# Base, tail and nose, 8 case landmarks, 2 contact points.
K = 13


def window(box):
    a, b, c, d = box
    side = max(24, 2 * max(c - a, d - b))
    return np.array([(a + c - side) / 2, (b + d - side) / 2, side])


def input4(rgb, mask, box, augment=False):
    x, y, s = window(box)
    M = np.array([[224 / s, 0, -224 * x / s], [0, 224 / s, -224 * y / s]])
    im = cv2.warpAffine(rgb, M, (224, 224), borderValue=(114, 114, 114))
    if augment:
        # Native recordings have softer optics, warmer highlights and darker dark cells.
        if random.random()<.7:
            sigma=random.uniform(.35,2.3)
            im=cv2.GaussianBlur(im,(0,0),sigma)
        gamma=random.uniform(.83,1.42)
        gain=np.array([random.uniform(.94,1.12),random.uniform(.93,1.05),random.uniform(.77,1.09)])
        lut=255*(np.arange(256,dtype='float32')[:,None]/255)**gamma*gain[None,:]+random.uniform(-5,5)
        im=cv2.LUT(im,np.clip(lut,0,255).astype('uint8').reshape(256,1,3))
    m = cv2.warpAffine(mask.astype("float32"), M, (224, 224))
    x3 = (im.astype("float32") / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(np.dstack([x3, m]).transpose(2, 0, 1).astype("float32")), (
        x,
        y,
        s,
    )


@functools.lru_cache(16)
def pair(stem):
    rgb = cv2.imread(stem + ".jpg")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), cv2.imread(stem + "-id.png", 0)


class Samples(Dataset):
    def __init__(self, root, split, pred=None):
        self.rows = []
        self.aug = split == "train"
        self.pred = Path(pred) if pred else None
        for f in sorted((root / "raw").glob("*.json")):
            m = json.loads(f.read_text())
            if m["split"] != split:
                continue
            for k, o in m["objects"].items():
                if o["area"] >= 12 and o["name"] in CLS:
                    self.rows.append((str(f.with_suffix("")), int(k), o))
            if self.pred is not None:
                det = self.pred / (f.stem + ".json")
                if det.exists():
                    for d in json.loads(det.read_text()):
                        if d["target"] is None:
                            self.rows.append(
                                (
                                    str(f.with_suffix("")),
                                    -1,
                                    dict(
                                        name="background",
                                        visible=d["box"],
                                        maskfile=str(self.pred / d["mask"]),
                                    ),
                                )
                            )
                        else:
                            o = m["objects"][str(d["target"])].copy()
                            o.update(
                                visible=d["box"], maskfile=str(self.pred / d["mask"])
                            )
                            self.rows.append(
                                (str(f.with_suffix("")), int(d["target"]), o)
                            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        stem, k, o = self.rows[i]
        rgb, ids = pair(stem)
        mask = ids == k
        box = np.array(o["visible"], float)
        name = o["name"]
        if "maskfile" in o:
            tile = cv2.imread(o["maskfile"], 0)
            if tile.shape == ids.shape:
                mask = tile > 0
            else:
                a, b, c, d = map(int, o["visible"])
                mask = np.zeros_like(ids, dtype=bool)
                mask[b:d, a:c] = tile > 0
        if self.aug:
            side = max(box[2:] - box[:2])
            box += np.random.uniform(-0.08, 0.08, 4) * side
            m = mask.astype("uint8")
            rad = random.choice([0, 1, 2])
            if rad:
                op = random.choice([cv2.erode, cv2.dilate])
                m = op(m, np.ones((2 * rad + 1,) * 2, "uint8"))
            mask = m
        x, (u, v, s) = input4(rgb, mask, box, augment=self.aug)
        if self.aug:
            x[:3] = x[:3] * random.uniform(0.92, 1.08) + random.uniform(-0.10, 0.1)
        pts = np.zeros((K, 2), "f")
        use = np.zeros(K, "f")
        for offset, values in [
            (0, [o["base"]] if "base" in o else []),
            (1, o.get("axis", [])),
            (3, o.get("refs", [])),
            (11, o.get("contacts", [])),
        ]:
            if len(values):
                pts[offset : offset + len(values)] = (np.array(values) - [u, v]) / s
                use[offset : offset + len(values)] = 1
        full = np.zeros(4, "f")
        valid = float("full" in o)
        if valid:
            full[:] = (np.array(o["full"]) - [u, v, u, v]) / s
        quality = np.array(
            [
                o.get("visible_fraction", -1),
                float(o.get("base_on_visible_mask", -1)),
                float(o.get("readable", -1)),
            ],
            dtype="f",
        )
        return (
            x,
            CLS.index(name),
            pts,
            use,
            full,
            valid,
            o.get("state", -1) if o.get("readable", True) else -1,
            quality,
        )


class Net(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        conv = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            conv.weight[:, :3].copy_(r.conv1.weight)
            conv.weight[:, 3:].zero_()
        self.stem = nn.Sequential(conv, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
        self.top = nn.Sequential(r.layer3, r.layer4, r.avgpool, nn.Flatten())
        self.heat = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, K, 1)
        )
        self.head = nn.Linear(512, len(CLS) + K * 2 + 4 + 3 + 3)

    def forward(self, x):
        f = self.stem(x)
        h = self.heat(f)
        v = self.head(self.top(f))
        c, p, b, s, q = v.split([len(CLS), 2 * K, 4, 3, 3], dim=1)
        return c, p.reshape(-1, K, 2), b, s, h, q


def objective(net, batch, dev):
    x, c, p, use, box, ok, side, quality = [a.to(dev) for a in batch]
    cls, reg, full, state, h, q = net(x)
    F = nn.functional
    w = use.float()
    err = F.smooth_l1_loss(reg, p, reduction="none", beta=0.07).mean(-1)
    loss = F.cross_entropy(cls, c) + 5 * (err * w).sum() / w.sum().clamp_min(1)
    boxerr = F.smooth_l1_loss(full, box.float(), reduction="none", beta=0.07).mean(1)
    loss += 2 * (boxerr * ok).sum() / ok.sum().clamp_min(1)
    if (quality >= 0).any():
        loss += F.binary_cross_entropy_with_logits(
            q[quality >= 0], quality[quality >= 0]
        )
    if (side >= 0).any():
        loss += F.cross_entropy(state[side >= 0], side[side >= 0])
    n = h.shape[-1]
    mask = (w > 0) & (p.amin(-1) >= 0) & (p.amax(-1) < 1)
    if mask.any():
        q = (p * n).long().clamp(0, n - 1)
        target = q[:, :, 1] * n + q[:, :, 0]
        loss += 0.3 * F.cross_entropy(h.flatten(2)[mask], target[mask])
    return loss, [(cls.argmax(1) == c).sum().item(), len(c)]


def decode(net, inputs, dev):
    x = torch.stack([v[0] for v in inputs]).to(dev)
    with torch.inference_mode():
        c, p, b, s, h, q = net(x)
    probs = c.softmax(1).cpu().numpy()
    h = h.flatten(2).softmax(-1).cpu().numpy()
    p = p.cpu().numpy()
    b = b.cpu().numpy()
    s = s.softmax(1).cpu().numpy()
    n = round(h.shape[-1] ** 0.5)
    out = []
    for i, (_, (u, v, side)) in enumerate(inputs):
        pp = p[i].copy()
        confidence = h[i].max(1)
        yy, xx = np.divmod(h[i].argmax(1), n)
        loc = (np.stack([xx, yy], -1) + 0.5) / n
        agree = (np.linalg.norm(loc - pp, axis=1) < 0.12) & (confidence > 0.06)
        pp[agree] = 0.65 * loc[agree] + 0.35 * pp[agree]
        out.append(
            dict(
                quality=q[i].sigmoid().cpu().numpy(),
                probs=probs[i],
                points=pp * side + [u, v],
                full=b[i] * side + [u, v, u, v],
                state=s[i],
                point_confidence=confidence,
            )
        )
    return out


class MixedImageBatches:
    """Each batch mixes scenes while keeping several objects from each native RGB in cache."""
    def __init__(self, dataset, size):
        self.size = size
        self.n = len(dataset)
        groups = {}
        for index, (stem, _, _) in enumerate(dataset.rows):
            groups.setdefault(stem, []).append(index)
        self.groups = list(groups.values())
    def __len__(self):
        return (self.n+self.size-1)//self.size
    def __iter__(self):
        blocks = []
        for items in self.groups:
            shuffled = random.sample(items, len(items))
            blocks.extend(shuffled[i:i+6] for i in range(0,len(shuffled),6))
        random.shuffle(blocks)
        batch = []
        for block in blocks:
            batch.extend(block)
            while len(batch) >= self.size:
                yield batch[:self.size]
                batch = batch[self.size:]
        if batch: yield batch


def train(args):
    torch.manual_seed(717)
    np.random.seed(717)
    random.seed(717)
    dev = args.device
    net = Net(not args.scratch and not args.resume).to(dev)
    if args.resume:
        net.load_state_dict(
            torch.load(args.resume, map_location=dev, weights_only=True)
        )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    datasets = [
        Samples(args.root, s, args.pred if s == "train" else None)
        for s in ["train", "valid"]
    ]
    if min(map(len, datasets)) < 1:
        raise ValueError("No train/validation instances")
    worker_opts = dict(num_workers=args.workers, persistent_workers=args.workers>0)
    loaders = [
        DataLoader(datasets[0], batch_sampler=MixedImageBatches(datasets[0], args.batch), **worker_opts),
        DataLoader(datasets[1], batch_size=args.batch, **worker_opts)
    ]
    best = float("inf")
    args.out.mkdir(exist_ok=True, parents=True)
    for epoch in range(args.epochs):
        row = {"epoch": epoch, "counts": list(map(len, datasets))}
        for mode, loader in zip(["train", "valid"], loaders):
            net.train(mode == "train")
            loss_sum = correct = count = 0
            for step, b in enumerate(loader):
                with torch.set_grad_enabled(mode == "train"):
                    loss, (hits, n) = objective(net, b, dev)
                    if mode == "train":
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                        opt.step()
                loss_sum += loss.item() * n
                correct += hits
                count += n
                if args.steps and step + 1 >= args.steps:
                    break
            row[mode] = dict(
                loss=loss_sum / count, accuracy=correct / count, objects=count
            )
        print(json.dumps(row), flush=True)
        if row["valid"]["loss"] < best:
            best = row["valid"]["loss"]
            torch.save(net.state_dict(), args.out / "B.pt")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--epochs", type=int, default=24)
    a.add_argument("--batch", type=int, default=48)
    a.add_argument("--device", default="cuda")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--lr", type=float, default=0.00018)
    a.add_argument("--steps", type=int)
    a.add_argument("--scratch", action="store_true")
    a.add_argument("--resume")
    a.add_argument("--pred")
    train(a.parse_args())
