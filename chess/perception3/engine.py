"""Inference from RGB and camera calibration. Does not accept scene ground truth."""

import json, time, os
from pathlib import Path
import numpy as np, cv2, torch
from data import NAMES, SYMS, tf, CORNERS, project, table_crops
from refiner import CLS, Net, input4, decode
from measure import board, clock, fuse, stereo_rocker, table_instances
from shape_vote import infer as shape_evidence


def distinct_pieces(detections):
    """Keep the highest score when two binary masks cover the same piece."""
    pieces = []
    areas = []
    for obj in sorted(detections, key=lambda o: -o["score"]):
        if obj["name"] not in SYMS:
            continue
        x, y, right, bottom = obj["box"]
        mask = obj["mask"]
        area = cv2.countNonZero(mask[y:bottom, x:right])
        for other, other_area in zip(pieces, areas):
            ox, oy, oright, obottom = other["box"]
            x0, y0 = max(x, ox), max(y, oy)
            x1, y1 = min(right, oright), min(bottom, obottom)
            if x0 >= x1 or y0 >= y1:
                continue
            overlap = cv2.bitwise_and(mask[y0:y1, x0:x1], other["mask"][y0:y1, x0:x1])
            if cv2.countNonZero(overlap) > 0.35 * min(area, other_area):
                break
        else:
            pieces.append(obj)
            areas.append(area)
    return pieces


class Engine:
    def __init__(self, a, b, device="cuda", *, mask_dedup=True):
        from rfdetr.detr import RFDETR
        import knight_axis

        self.a = RFDETR.from_checkpoint(str(a), device=device)
        self.b = Net().to(device).eval()
        self.b.load_state_dict(torch.load(b, map_location=device, weights_only=True))
        self.knight_axis = knight_axis.load(device)
        self.device = device
        self.mask_dedup = mask_dedup
        self.class_fusion=os.environ.get("CHESS_CLASS_FUSION","cad")
        if self.class_fusion not in ("cad","appearance"):
            raise ValueError("unknown CHESS_CLASS_FUSION")

    def detect(self, images, mats):
        chips = [
            cv2.warpPerspective(im, M, (768, 768), borderValue=(114, 114, 114))
            for im, M in zip(images, mats)
        ]
        det = self.a.predict(chips, threshold=0.3)
        if not isinstance(det, list):
            det = [det]
        rows = []
        for im, M, objects in zip(images, mats, det):
            ih, iw = im.shape[:2]
            cur = []
            inv = np.linalg.inv(M)
            for name, score, mask in zip(
                objects.data["class_name"],
                objects.confidence,
                objects.mask if objects.mask is not None else [],
            ):
                if name not in NAMES:
                    raise ValueError(f"Unexpected checkpoint category {name}")
                m = (
                    tf.map_mask(mask.astype("uint8"), inv, 768)
                    if ih == iw == 768
                    else cv2.warpPerspective(
                        mask.astype("uint8"), inv, (iw, ih), flags=cv2.INTER_NEAREST
                    )
                )
                x, y, w, h = cv2.boundingRect(m)
                if w * h:
                    cur.append(
                        dict(
                            name=name,
                            mask=m,
                            box=[x, y, x + w, y + h],
                            score=float(score),
                        )
                    )
            rows.append(cur)
        return rows

    def refine(self, im, objects):
        targets = [o for o in objects if o["name"] in CLS]
        inputs = [input4(im, o["mask"], o["box"]) for o in targets]
        for i in range(0, len(inputs), 32):
            for o, v in zip(
                targets[i : i + 32], decode(self.b, inputs[i : i + 32], self.device)
            ):
                if o["name"] in SYMS:
                    o["refiner_class"]=CLS[int(np.argmax(v["probs"]))]
                    # A predicts the class from the surrounding board. B supplies
                    # an alternative distribution for the fraction of uncertain detections.
                    v["probs"] *= 1-o["score"]
                    v["probs"][SYMS.index(o["name"])]+=o["score"]
                o.update(v)
        return [o for o in targets if CLS[int(o["probs"].argmax())] != "background"]

    def observe(self, frames, turn_clock=None):
        cams, images = zip(*frames)
        if any(list(im.shape[1::-1]) != list(cam["size"]) for cam, im in frames):
            raise ValueError("calibration_resolution_mismatch")
        start = time.monotonic()
        wide = self.detect(
            images,
            [
                tf.square_crop([[0, 0], [im.shape[1] - 1, im.shape[0] - 1]], 768, 0)
                for im in images
            ],
        )
        wide_done = time.monotonic()
        B = board(list(zip(cams, images, wide)))
        mats = []
        indexes = []
        for i, c in enumerate(cams):
            if c["camera"] == "shoulder_down":
                for _, M in table_crops(c, B):
                    mats.append(M)
                    indexes.append(i)
            uv = project(c, B, CORNERS)
            if uv is None:
                continue
            w, h = c["size"]
            if (uv.max(0) < 0).any() or (uv.min(0) >= [w, h]).any():
                continue
            high = project(c, B, CORNERS + [0, 0, 0.098])
            M = (
                tf.board_crop(uv)
                if c["camera"] == "wrist"
                else tf.square_crop(
                    np.vstack([uv, high]) if high is not None else uv, 768, 0.06
                )
            )
            mats.append(M)
            indexes.append(i)
        board_done = time.monotonic()
        by_index = {}
        for j in range(0, len(indexes), 4):
            ids = indexes[j : j + 4]
            for i, det in zip(
                ids, self.detect([images[k] for k in ids], mats[j : j + 4])
            ):
                by_index.setdefault(i, []).extend(det)
        crop_done = time.monotonic()
        views = []
        cl = []
        for i, (cam, im, allobj) in enumerate(zip(cams, images, wide)):
            crop = by_index.get(i, [])
            # Keep off-board pieces from the wide frame. Crop and wide detections of the same piece get a single vote.
            candidates = crop + allobj
            if self.mask_dedup:
                pieces = distinct_pieces(candidates)
            else:
                pieces = sorted((o for o in candidates if o["name"] in SYMS),
                                key=lambda o: -o["score"])
            objects = self.refine(
                im, pieces + [o for o in allobj if o["name"] == "clock"]
            )
            views.append((cam, [o for o in objects if o["name"] in SYMS]))
            clocks = [
                o for o in objects if o["name"] == "clock" and o["quality"][2] >= 0.5
            ]
            if clocks:
                o = max(clocks, key=lambda o: o["score"])
                cl.append((cam, o["points"], o["state"]))
        detail_done = time.monotonic()
        d = fuse(views, B)
        if getattr(self,"inspect_objects",False):
            self.last_views=views
        for cam, obs in views:
            if cam["camera"]!="wrist" or not obs:continue
            uv=project(cam,B,CORNERS)
            if uv is None or (uv.min(0)<0).any() or (uv.max(0)>=cam["size"]).any():continue
            primary=fuse([(cam,obs)],B)
            d["other_piece_view"]={k:d[k] for k in ("pieces","duplicates")}
            d.update(pieces=primary["pieces"],duplicates=primary["duplicates"],selected_piece_view="wrist",
                     merged=primary["merged"],clashes=primary["clashes"])
            break
        if self.class_fusion=="cad" and d.get("selected_piece_view")=="wrist" and len(views)>1:
            for sq,v in shape_evidence(d["pieces"],views,B).items():
                if len(v["observations"])<2:continue
                obj=d["pieces"][sq]
                obj["appearance_symbol"]=obj["symbol"]
                # A mask extending by 1/16 of a projected width beyond the CAD
                # outline contributes one log-likelihood unit. Calibrated on the three development clips.
                logits=np.asarray(v["logvotes"])-16*np.asarray(v["geometry"])
                p=np.exp(logits-logits.max());p/=p.sum()
                obj.update(probs=p.tolist(),symbol=SYMS[int(p.argmax())])
        vacancy = []
        for cam, img, objects in zip(cams, images, wide):
            if not objects:
                continue
            # A clear patch must be visible through the actual calibrated view.
            # Distance to foreground covers the footprint of the piece at the candidate.
            occupied = np.zeros(img.shape[:2], np.uint8)
            for o in objects:
                occupied |= o["mask"].astype(np.uint8)
            occupied[[0, -1], :] = 1
            occupied[:, [0, -1]] = 1
            vacancy.append((cam, cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 5)))
        d["placement_views"] = vacancy
        # Return the raw board even when clocks are hidden, so the evaluator can isolate the failure.
        try:
            d.update(clock(cl, B))
            d["clock_method"]="landmarks"
        except ValueError as e:
            d["clock_error"] = str(e)
        measured=stereo_rocker(frames,wide,B)
        if measured is None and turn_clock is not None:
            # The search view observed the clock in this same turn before the wrist
            # moved to frame the board. It is never carried across an opponent move.
            measured=dict(turn_clock,clock_method="stereo_rocker/search")
        if measured is not None:
            d.update(measured)
            d.pop("clock_error",None)
        table_instances(d)
        d["timings_s"] = dict(
            wide=wide_done - start,
            board=board_done - wide_done,
            crop=crop_done - board_done,
            detail_and_dedup=detail_done - crop_done,
            fusion=time.monotonic() - detail_done,
        )
        return d

    def knight(self, image, cam, B, xy=None):
        h, w = image.shape[:2]
        whole=tf.square_crop([[0, 0], [w - 1, h - 1]], 768, 0)
        objs=self.detect([image],[whole])[0]
        if xy is None:
            return self.refine(image,[o for o in objs if o["name"].lower()=="n"])
        # The previous overview identifies the requested object. At pregrasp we
        # measure the base regardless of the detected class. AxisNet sees the RGB crop.
        x,y=map(float,xy)
        volume=[[x+u,y+v,z] for u in (-.024,.024) for v in (-.024,.024) for z in (0,.075)]
        prism=project(cam,B,volume)
        if prism is None:return []
        lo,hi=prism.min(0),prism.max(0)
        def nearby(items):
            return [o for o in items if o['name'] in SYMS and
                    (np.minimum(o['box'][2:],hi)>np.maximum(o['box'][:2],lo)).all()]
        region=nearby(objs)
        local=self.detect([image],[tf.square_crop(prism,768,.65)])[0]
        return self.refine(image, region + nearby(local))
