"""Domain check on archived physical camera pairs, without stock memory."""

from view import *
from score12 import diff
import royals

cv2.setNumThreads(2)
with (D / "archive-check.jsonl").open("w") as f:
    for path, fen in json.loads(
        (ROOT / "variable/v2/archive.json").read_text()
    ).items():
        b = chess.Board(fen)
        r = dict(frame=path)
        try:
            ims = [
                cv2.imread(str(ROOT / path.replace("-0.jpg", f"-{i}.jpg")))[
                    :, :, ::-1
                ].copy()
                for i in [0, 1]
            ]
            d = observe(ims)
            r["live"] = diff(b, d)
            r["experimental"] = diff(b, royals.measured(ims, d))
        except Exception as ex:
            r["error"] = str(ex)
        print(dump(r), file=f, flush=True)
