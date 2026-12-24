from common import *
import real_view as v, real_clock, cv2, time
from functools import lru_cache


@lru_cache(None)
def distortion():
    c = cams["wrist"]
    K = np.array(c["K"])
    w, h = c["size"]
    p = np.indices((h, w))[::-1].transpose(1, 2, 0).astype("f")
    return cv2.undistortPoints(p.reshape(-1, 1, 2), K, np.array(c["D"]), P=K).reshape(
        h, w, 2
    )


def pair(tag):
    ims = [
        cv2.imread(str(W / f"{tag}-{k}.jpg"))[:, :, ::-1].copy()
        for k in ["wrist", "shoulder_down"]
    ]
    ims[0] = cv2.remap(ims[0], distortion(), None, cv2.INTER_LINEAR)
    return ims


def side(d):
    m = d["clock"]
    p = np.array(m["corners_world"])
    x = p[:2].mean(0) - p[2:].mean(0)
    x /= np.linalg.norm(x)
    # The side to press is the currently raised end, independently of colour.
    d["point"] = p.mean(0) + (0.028 if m["pressed"] == "left" else -0.028) * x
    return d


def observe(ims, reserved=()):
    return side(v.observe(ims, reserved))


if __name__ == "__main__":
    ims = pair("ref00")
    print(v.clock(ims))
    d = observe(ims)
    print(v.position(d), d["B"], d["point"])
sys.path.insert(0, str(ROOT / "variable/v2"))
import predict


@lru_cache(None)
def model(name):
    return cv2.dnn.readNetFromONNX(str(ROOT / f"variable/v2/{name}.onnx"))


def improved(ims, d, name="metric"):
    out = dict(d)
    out["pieces"] = predict.decode(
        predict.logits(
            cv2.undistort(
                ims[0], np.array(cams["wrist"]["K"]), np.array(cams["wrist"]["D"])
            ),
            d["B"],
            model(name),
        )
    )
    return out
