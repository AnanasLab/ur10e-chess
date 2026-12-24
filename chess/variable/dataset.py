from geometry import *
import sys


def build(folder):
    X = []
    D = []
    Y = []
    for path in sorted(folder.glob("*-wrist.jpg")):
        i = int(path.name[:5])
        if i % 10 == 0:
            continue
        j = json.loads((folder / f"{i:05}.json").read_text())
        B = np.array(j["T_world_board"])
        im = cv.imread(str(path))[:, :, ::-1].copy()
        x, d = inputs(im, B)
        y = np.zeros((64, 5), np.float32)
        for p in j["pieces"]:
            k = NAMES.index(p["square"])
            a = p["yaw"]
            y[k] = [
                SYMS.index(p["symbol"]),
                *((p["xy"] - XY[k]) / 0.005),
                np.cos(a),
                np.sin(a),
            ]
        X.append(x)
        D.append(d)
        Y.append(y)
    return [np.concatenate(v) for v in (X, D, Y)]
