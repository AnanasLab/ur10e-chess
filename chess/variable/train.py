from dataset import *
import torch, torch.nn as nn, torch.nn.functional as F, time

torch.manual_seed(401)
torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True


def block(a, b, s):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            block(8, 32, 1),
            block(32, 32, 2),
            block(32, 48, 1),
            block(48, 64, 2),
            block(64, 64, 1),
            block(64, 96, 2),
            block(96, 96, 1),
            block(96, 128, 2),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 16 + 2, 192), nn.SiLU(), nn.Linear(192, 17)
        )

    def forward(self, x, d):
        a = d[:, :, None, None].expand(-1, -1, 64, 64)
        return self.head(torch.cat([self.body(torch.cat([x, a], 1)), d], 1))


def train(folder, epochs, out):
    X, D, Y = [torch.as_tensor(v, device="cuda") for v in build(folder)]
    X = X.permute(0, 3, 1, 2)
    print(len(X), "squares", flush=True)
    model = Net().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, epochs=epochs, steps_per_epoch=(len(X) + 383) // 384, pct_start=0.13
    )
    for ep in range(epochs):
        model.train()
        stats = []
        t = time.time()
        for ix in torch.randperm(len(X), device="cuda").split(384):
            x = X[ix].float() / 255
            d = D[ix].clone()
            y = Y[ix].clone()
            k = y[:, 0].long()
            for _ in range(np.random.randint(4)):
                x = torch.rot90(x, 1, (2, 3))
                d = torch.stack([-d[:, 1], d[:, 0]], 1)
                y[:, 1:] = torch.stack([-y[:, 2], y[:, 1], -y[:, 4], y[:, 3]], 1)
            rand = lambda c: torch.rand(len(ix), c, 1, 1, device="cuda")
            x = (
                x * (0.65 + 0.55 * rand(1) + 0.19 * rand(3).repeat(1, 2, 1, 1))
                + 0.08 * (rand(1) - 0.5)
                + 0.013 * torch.randn_like(x)
            ).clamp(0, 1)
            if np.random.rand() < 0.3:
                x = F.avg_pool2d(x, 3, 1, 1)
            z = model(x, d)
            obj = k != 0
            kn = (k == 2) | (k == 8)
            loss = (
                F.cross_entropy(z[:, :13], k)
                + 2 * ((z[:, 13:15] - y[:, 1:3]).square().sum(1) * obj).mean()
                + 5 * ((z[:, 15:] - y[:, 3:]).square().sum(1) * kn).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            stats.append(
                torch.stack([loss.detach(), (z[:, :13].argmax(1) == k).float().mean()])
            )
        print(
            ep,
            torch.stack(stats).mean(0).tolist(),
            round(time.time() - t, 2),
            flush=True,
        )
        if ep + 1 in (epochs, epochs // 2):
            torch.onnx.export(
                model.eval(),
                (X[:64].float(), D[:64]),
                out,
                opset_version=15,
                dynamo=False,
                input_names=["rgb", "slope"],
            )


if __name__ == "__main__":
    np.random.seed(401)
    train(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
