"""Compute per-case scores from the selected judgments and decoded frames."""
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json

from PIL import Image, ImageSequence
import numpy as np

from .metrics.reference_adherence import POINTS, score as reference_score
from .metrics.s1_frame_budget import score as s1_score
from .metrics.s2_event_order import score as s2_score
from .metrics.s3_cropping import score as s3_score
from .metrics.h1_frame_budget import score as h1_score

ANCHORS = json.loads(Path(__file__).with_name("calibration.json").read_text())


def setup_bim(model):
    if not model or not model.is_file():
        raise ValueError("M5 requires --bim-model pointing to the frozen BiM-VFI ONNX export")
    from .metrics import m5_interpolation as bim
    if sha256(model.read_bytes()).hexdigest() != bim.MODEL_HASH:
        raise ValueError("BiM-VFI model checksum mismatch")
    return bim.init(model)


def pixels(box, width, height):
    a, b, c, d = box
    return [a*width//1000, b*height//1000, (c*width+999)//1000, (d*height+999)//1000]


def scores_for_case(cid, tasks, result, gif, bim, output):
    scores, details = {}, {}
    delays = result["durations_ms"]
    n = len(delays)
    for dim, judgment in result["judgments"].items():
        note = tasks[dim]
        if dim == "M1":
            import sqlite3
            from .metrics import m1_camera
            with Image.open(gif) as image:
                boxes = [{"xyxy_pixels": pixels(r["xyxy_1000"], *image.size)} for r in judgment["regions"]]
                frames = [np.asarray(f.convert("L")) for f in ImageSequence.Iterator(image)]
            with sqlite3.connect(output / "landmarks.sqlite3", timeout=60) as cache:
                cache.execute("CREATE TABLE IF NOT EXISTS landmarks (id TEXT, digest TEXT, regions TEXT NOT NULL, PRIMARY KEY(id, digest))")
                key = (cid, result["gif_sha256"])
                cache.execute("INSERT OR IGNORE INTO landmarks VALUES (?, ?, ?)", (*key, json.dumps(boxes)))
                stored, = cache.execute("SELECT regions FROM landmarks WHERE id=? AND digest=?", key).fetchone()
            m1_camera.cv.setRNGSeed(0)
            scores[dim] = m1_camera.measure(frames, json.loads(stored))["m1"]
        elif dim in ("M2", "M3", "M4"):
            ratings = [POINTS[j["rating"]] for j in judgment["judgments"]]
            scores[dim] = 100 * (math.prod(ratings) if dim == "M3" else mean(ratings))
        elif dim == "M5":
            from .metrics.m6_junction import quality
            with Image.open(gif) as image:
                roi = pixels(judgment["region_xyxy_1000"], *image.size)
            from .metrics.m5_interpolation import measure
            signals = measure(bim, output, cid, gif, roi)
            anchors = ANCHORS["M5"]
            numeric = quality(signals["roi_mae"], anchors["clean_anchor"], anchors["severe_anchor"])
            scores[dim] = 80 * (1 - len(judgment["faults"]) / (n-1)) + .2 * numeric
        elif dim == "M6":
            from .metrics.m6_junction import measure, quality
            signal = measure(gif)
            anchors = ANCHORS["M6"]
            scores[dim] = 80 * POINTS[judgment["rating"]] + .1 * sum(
                quality(signal[k+"_error"], anchors[k]["low"], anchors[k]["high"]) for k in ("frame", "flow"))
        elif dim == "H1":
            detail = h1_score(note, judgment["judgments"], delays)
            scores[dim] = detail["h1"]
            details["frame_budget"] = dict(task=note["task"], family=note["family"],
                                           timing=detail["timing"], slot_credits=detail["slot_credits"])
        elif dim in ("R1", "R2", "R4", "R5"):
            scores[dim] = reference_score(note, judgment["judgments"], n, dimension=dim)
        elif dim in ("S1", "S2"):
            scorer = s1_score if dim == "S1" else s2_score
            scores[dim] = scorer(note, judgment["judgments"], n)[dim.lower()]
        elif dim == "S3":
            extractions = [defect for defect in judgment["defects"] if defect["origin"] == "extraction"]
            scores[dim] = s3_score(extractions, delays)["s3"]
        else:
            raise ValueError(f"Missing score reducer for {dim}")
    return scores, details
