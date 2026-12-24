from side_view import *
import chess

cv.setNumThreads(3)
cache = Path(sys.argv[1])
name = sys.argv[2]
limit = int(sys.argv[3])
weights = [0, 2, 4, 8, 12, 16, 24, 32]
stats = np.zeros((len(weights), 4), int)
for i, (path, fen) in enumerate(
    list(json.loads((HERE / "archive.json").read_text()).items())[:limit]
):
    f = ROOT / (path[:-5] + "1.jpg")
    z = np.load(cache / f"{name}-{i}.npy")
    B = np.load(cache / f"{i}.npy")
    ef = cache / f"side-{name}-{i}.npy"
    if not ef.exists():
        im = pinhole(cv.imread(str(f))[:, :, ::-1], cams["shoulder_down"])
        np.save(ef, evidence(im, B, z))
    e = np.load(ef)
    b = chess.Board(fen)
    truth = {chess.square_name(s): p.symbol() for s, p in b.piece_map().items()}
    for j, w in enumerate(weights):
        v = combine(z, e, w)
        kit = {s: o["symbol"] for s, o in decode(v).items()}
        raw = dict(zip(NAMES, [SYMS[k] for k in v[:, :13].argmax(1)]))
        for t, p in enumerate([raw, kit]):
            n = sum(p.get(s, ".") == truth.get(s, ".") for s in NAMES)
            stats[j, t * 2 : t * 2 + 2] += [n == 64, n]
        np.save(cache / f"{name}-side{w}-{i}.npy", v)
print(json.dumps(dict(zip(weights, stats.tolist())), indent=2))
