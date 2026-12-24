"""Reference experiment with existing weights and the new legal-transition solver."""

import cv2, numpy as np
from scipy.special import softmax
from position import raw, resolve, SYMS
from scenes import cams


def reconcile(ims, secondary, previous):
    from view import predict, model

    c = cams["wrist"]
    z = predict.logits(
        cv2.undistort(ims[0], np.array(c["K"]), np.array(c["D"])),
        secondary["B"],
        model("metric"),
    )
    pieces = predict.decode(z)
    for sq, v in zip(predict.NAMES, z):
        if sq in pieces:
            pieces[sq]["probs"] = softmax([v[predict.SYMS.index(k)] for k in SYMS])
    d = dict(secondary, pieces=pieces)
    out, reason = resolve(d, previous)
    method = "metric"
    if out is None:
        # The CAD silhouette fit on wrist + shoulder is independent evidence.
        # Its measured identity competes with the primary score. Keep the measured XY.
        method = "metric+silhouette"
        for sq, o in pieces.items():
            other = secondary["pieces"].get(sq)
            if other is None:
                continue
            add = np.zeros(len(SYMS))
            add[SYMS.index(other["symbol"])] = 1
            o["probs"] = (o["probs"] + add) * 0.5
        out, why = resolve(d, previous)
        if out is None:
            raise ValueError(f"Unresolved camera observations: {reason}; {why}")
    for sq, sym in raw(out).items():
        pieces[sq]["symbol"] = sym
    return d, out, method
