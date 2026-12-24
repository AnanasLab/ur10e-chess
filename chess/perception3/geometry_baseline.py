import numpy as np, cv2


def distort(im, c):
    h, w = im.shape[:2]
    uv = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0).copy().reshape(-1, 1, 2)
    K = np.array(c["K"])
    m = cv2.undistortPoints(uv, K, np.array(c["D"]), P=K).reshape(h, w, 2)
    return cv2.remap(im, m, None, cv2.INTER_LINEAR)
