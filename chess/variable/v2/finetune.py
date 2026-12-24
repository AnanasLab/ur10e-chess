"""Continue the exported network, including its folded batch normalization."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Net, torch, nn, F
from geometry import *
from bounds import collision
import onnx
from onnx import numpy_helper
import time, copy


def restore(path):
    graph = onnx.load(str(path)).graph
    values = {
        t.name: torch.from_numpy(numpy_helper.to_array(t).copy())
        for t in graph.initializer
    }
    model = Net()
    for block, node in zip(
        list(model.body)[:-1],
        [n for n in graph.node if n.op_type == "Conv"],
        strict=True,
    ):
        layer = block[0]
        layer.weight = nn.Parameter(values[node.input[1]])
        layer.bias = nn.Parameter(values[node.input[2]])
        block[1] = nn.Identity()
    for k, p in model.head.named_parameters():
        p.data.copy_(values["head." + k])
    # Check numerical equivalence before the first update.
    test = cv.dnn.readNetFromONNX(str(path))
    x = torch.rand(64, 6, 64, 64)
    d = torch.rand(64, 2) - 0.5
    test.setInput(x.numpy(), "rgb")
    test.setInput(d.numpy(), "slope")
    diff = float(np.max(abs(test.forward() - model(x, d).detach().numpy())))
    print("restored max error", diff, flush=True)
    assert diff < 0.003
    return model


def sensor(im, rng):
    # Sample point spread, edge enhancement, read noise and JPEG at native resolution.
    a = im.astype("f")
    a = cv.GaussianBlur(a, (5, 5), rng.uniform(0.30, 0.90))
    a += rng.uniform(0.1, 1.3) * (a - cv.GaussianBlur(a, (5, 5), 1))
    a += rng.normal(0, rng.uniform(1, 5), a.shape).astype("f")
    return cv.imdecode(
        cv.imencode(
            ".jpg",
            np.uint8(a.clip(0, 255)),
            [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 98))],
        )[1],
        1,
    )


def dataset(folder, limit):
    rng = np.random.default_rng(572)
    rows = []
    for i in range(limit):
        if i % 10 == 0:
            continue
        j = json.loads((folder / f"{i:05}.json").read_text())
        B = np.array(j["T_world_board"])
        assert not collision(B, np.array(j["T_world_clock"]))
        im = cv.imread(str(folder / f"{i:05}-wrist.jpg"))
        for copy_id in range(2):
            jitter = pose(*rng.normal(0, 0.00048, 2), 0, rng.normal(0, 0.0017))
            x, d = inputs(
                (
                    sensor(im, rng)[:, :, ::-1].copy()
                    if copy_id
                    else im[:, :, ::-1].copy()
                ),
                B @ jitter,
            )
            y = np.zeros((64, 5), np.float32)
            for p in j["pieces"]:
                k = NAMES.index(p["square"])
                a = p["yaw"] - np.arctan2(jitter[1, 0], jitter[0, 0])
                xy = apply(np.linalg.inv(jitter), [*p["xy"], 0])[:2]
                y[k] = [
                    SYMS.index(p["symbol"]),
                    *((xy - XY[k]) / 0.005),
                    np.cos(a),
                    np.sin(a),
                ]
            rows.append((x, d, y))
    return [torch.as_tensor(np.concatenate(a), device="cuda") for a in zip(*rows)]


def run(folder, limit, epochs, out):
    torch.manual_seed(163)
    np.random.seed(163)
    cv.setNumThreads(2)
    model = (
        restore(Path(__file__).resolve().parents[1] / "pieces.onnx")
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    X, D, Y = dataset(folder, limit)
    X = X.permute(0, 3, 1, 2)
    print(len(X), "crops", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00008)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.000065,
        epochs=epochs,
        steps_per_epoch=(len(X) + 255) // 256,
        pct_start=0.15,
    )
    for ep in range(epochs):
        model.train()
        stats = []
        for ix in torch.randperm(len(X), device="cuda").split(256):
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
                x ** (0.77 + 0.53 * rand(1))
                * (0.76 + 0.37 * rand(1) + 0.17 * rand(3).repeat(1, 2, 1, 1))
                + 0.09 * (rand(1) - 0.4)
                + 0.011 * torch.randn_like(x)
            ).clamp(0, 1)
            # Broad reflected highlights wash out wood grain. Sensor noise is spatially
            # correlated after demosaicing and resampling to the square grid.
            axis = torch.linspace(-1, 1, 64, device=x.device)
            r2 = (axis - (rand(1) - 0.5) * 3).square() + (
                axis[:, None] - (rand(1) - 0.5) * 3
            ).square()
            glare = 0.32 * rand(1) ** 2 * torch.exp(-r2 / (0.4 + rand(1) * 4))
            x = x + glare * (0.55 + 0.45 * x)
            noise = F.interpolate(
                torch.randn(len(ix), 1, 38, 38, device=x.device),
                size=64,
                mode="bilinear",
            )
            x = (x + noise * 0.032 * rand(1)).clamp(0, 1)
            if np.random.rand() < 0.3:
                x = F.avg_pool2d(x, 3, 1, 1)
            z = model(x, d)
            obj = k != 0
            kn = (k == 2) | (k == 8)
            loss = (
                F.cross_entropy(z[:, :13], k)
                + 2 * ((z[:, 13:15] - y[:, 1:3]).square().sum(1) * obj).mean()
                + 4 * ((z[:, 15:] - y[:, 3:]).square().sum(1) * kn).mean()
            )
            with torch.no_grad():
                teacher = anchor(x, d)
            loss = loss + 0.0015 * (z[:, :13] - teacher[:, :13]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            stats.append(
                torch.stack([loss.detach(), (z[:, :13].argmax(1) == k).float().mean()])
            )
        print(ep, torch.stack(stats).mean(0).tolist(), flush=True)
    torch.save(model.state_dict(), str(out) + ".pt")
    for weight in (0.35, 0.65, 1.0):
        mixed = copy.deepcopy(anchor)
        with torch.no_grad():
            for a, b in zip(mixed.parameters(), model.parameters()):
                a.lerp_(b, weight)
        path = out if weight == 1 else out + f".{int(100*weight)}.onnx"
        torch.onnx.export(
            mixed.eval(),
            (X[:64].float(), D[:64]),
            path,
            opset_version=15,
            dynamo=False,
            input_names=["rgb", "slope"],
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
