from predict import *
from collections import Counter
import chess

cv.setNumThreads(2)


def compare(models, cache, limit):
    manifest = json.loads((HERE / "archive.json").read_text())
    results = {
        k: {"raw": Counter(), "kit": Counter(), "errors": Counter()} for k in models
    }
    cache = Path(cache)
    cache.mkdir(exist_ok=True, parents=True)
    for idx, (path, fen) in enumerate(list(manifest.items())[:limit]):
        im = pinhole(cv.imread(str(ROOT / path))[:, :, ::-1], cams["wrist"])
        posefile = cache / f"{idx}.npy"
        if not posefile.exists():
            np.save(posefile, localize(im)[1])
        B = np.load(posefile)
        truth = {
            chess.square_name(s): p.symbol()
            for s, p in chess.Board(fen).piece_map().items()
        }
        for name, model in models.items():
            z = logits(im, B, model)
            np.save(cache / f"{name}-{idx}.npy", z)
            raw = {s: SYMS[k] for s, k in zip(NAMES, z[:, :13].argmax(1))}
            kit = {s: o["symbol"] for s, o in decode(z).items()}
            for method, pred in [("raw", raw), ("kit", kit)]:
                wrong = [
                    s + truth.get(s, ".") + ">" + pred.get(s, ".")
                    for s in NAMES
                    if truth.get(s, ".") != pred.get(s, ".")
                ]
                c = results[name][method]
                c["frames"] += 1
                c["exact"] += int(not wrong)
                c["correct_squares"] += 64 - len(wrong)
                if method == "kit":
                    results[name]["errors"].update(wrong)
    return results


if __name__ == "__main__":
    models = {Path(f).stem: cv.dnn.readNetFromONNX(f) for f in sys.argv[3:]}
    print(json.dumps(compare(models, sys.argv[1], int(sys.argv[2])), indent=2))
