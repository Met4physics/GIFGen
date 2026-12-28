"""Select joint judgments from the frozen rubric bank and resolve H4 dependencies."""
import json
from fractions import Fraction

NO_EXTRACTION = "Native GIF delivery has no generated sheet or extraction rectangles."


def select_case(tasks, selected, has_sheet, size, excluded=()):
    crop_metric = "S3"
    long_case = "H1" in tasks
    needs_h4 = long_case and "H4" in selected
    wanted = set(selected)
    if needs_h4 and crop_metric not in excluded:
        wanted.add(crop_metric)
    active = {dim: rule for dim, rule in tasks.items() if dim in wanted}
    na = {}
    if crop_metric in active and not has_sheet:
        del active[crop_metric]
        na[crop_metric] = NO_EXTRACTION
    h4 = None
    if needs_h4:
        width, height = size
        ratio = Fraction(width, height)
        h4 = dict(frame_size=[width, height], frame_aspect_ratio=f"{ratio.numerator}:{ratio.denominator}",
                  crop=dict(source=crop_metric, status="pending") if has_sheet else
                  dict(source=crop_metric, status="N/A", score=None, reason=NO_EXTRACTION))
        if crop_metric in excluded:
            h4["crop"] = dict(source=crop_metric, status="excluded", score=None)
    return active, na, h4


def subset_ids(root, cases, name):
    """Use stable index flags so adding a local photograph never changes the bundled split."""
    if name not in ("bundled", "text"):
        raise ValueError(f"Unknown task subset: {name}")
    ids = []
    seen = set()
    with (root / "cases.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            cid = row["id"]
            if cid in seen or cid not in cases or row["prompt"] != cases[cid]["prompt"]:
                raise ValueError(f"Duplicate or inconsistent index entry: {cid}")
            seen.add(cid)
            if type(row["requires_external_photo"]) is not bool:
                raise ValueError(f"Invalid external photo flag for {cid}")
            if row["input_type"] not in ("image", "text", "gif"):
                raise ValueError(f"Unknown input type for {cid}")
            included = (not row["requires_external_photo"] if name == "bundled"
                        else row["input_type"] == "text")
            if included:
                ids.append(cid)
    if seen != set(cases):
        raise ValueError("cases.jsonl and benchmark.json cover different tasks")
    if not ids:
        raise ValueError(f"No matching tasks in the {name} subset")
    return ids
