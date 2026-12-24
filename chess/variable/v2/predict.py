"""One calibrated wrist image, no move history or expected occupancy."""

from locate_board import *
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent


def decode(z):
    # Each physical piece can occur at most once. Any number may be off the board.
    pool = "." * 64 + "PPPPPPPPNNBBRRQKppppppppnnbbrrqk"
    labels = np.array([SYMS.index(k) for k in pool])
    cost = -z[:, labels].copy()
    cost[np.ix_(np.r_[0:8, 56:64], np.flatnonzero((labels == 1) | (labels == 7)))] = (
        np.inf
    )
    rows, cols = linear_sum_assignment(cost)
    return {
        NAMES[i]: dict(
            symbol=pool[c],
            x=float(XY[i, 0] + 0.005 * z[i, 13]),
            y=float(XY[i, 1] + 0.005 * z[i, 14]),
            yaw=float(np.arctan2(z[i, 16], z[i, 15])),
        )
        for i, c in zip(rows, cols)
        if pool[c] != "."
    }


@lru_cache(None)
def trained():
    return cv.dnn.readNetFromONNX(str(HERE / "pieces.onnx"))


def position(im):
    _, B = localize(im)
    return B, decode(logits(im, B, trained()))
