from locate_board import *
import chess, detect, collections

HERE = Path(__file__).resolve().parent


def run(weights, limit=100, legacy=False):
    model = cv.dnn.readNetFromONNX(str(weights))
    count = collections.Counter()
    errors = collections.Counter()
    rows = []
    for path, fen in list(json.loads((HERE / "archive.json").read_text()).items())[
        :limit
    ]:
        f = ROOT / path
        im = pinhole(cv.imread(str(f))[:, :, ::-1], cams["wrist"])
        truth = {
            chess.square_name(s): p.symbol()
            for s, p in chess.Board(fen).piece_map().items()
        }
        count["frames"] += 1
        try:
            score, B = (board if legacy else localize)(im)
        except ValueError:
            continue
        count["localized"] += 1
        pred = detect.pieces(im, B, model)
        wrong = []
        for sq in NAMES:
            a = truth.get(sq, ".")
            b = pred.get(sq, {}).get("symbol", ".")
            if a != b:
                errors[a + ">" + b] += 1
                wrong.append(sq + a + ">" + b)
        count["correct_squares"] += 64 - len(wrong)
        count["exact"] += int(not wrong)
        rows.append(dict(frame=f.name, wrong=wrong))
    return dict(counts=dict(count), confusions=dict(errors.most_common()), frames=rows)


if __name__ == "__main__":
    print(
        json.dumps(run(sys.argv[1], int(sys.argv[2]), "--legacy" in sys.argv), indent=2)
    )
