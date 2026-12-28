"""Load frozen references and score the third category's criterion ratings."""

import hashlib
from statistics import mean

from PIL import Image


POINTS = {"full": 1, "partial": 0.5, "unmet": 0}


def checked_source(row, data):
    path = (data / row["input_path"]).resolve()
    if not path.is_relative_to(data.resolve()):
        raise ValueError("Reference must be inside the benchmark data directory")
    if not path.is_file():
        raise ValueError(
            f"Missing {row['input_path']} for {row['id']}. "
            "See the External photographs section in the dataset README or use --subset bundled to skip these tasks."
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["input_sha256"]:
        raise ValueError(f"Frozen reference hash differs for {row['id']}")
    return path, digest


def attach_source(row, data, scratch, attachments):
    path, digest = checked_source(row, data)
    start = len(attachments) + 1
    with Image.open(path) as source:
        durations = []
        if "frame_count" in row:
            loop = source.info.get("loop")
            for i in range(source.n_frames):
                source.seek(i)
                durations.append(source.info["duration"])
                frame = scratch / f"source_{i+1:02}.png"
                source.convert("RGB").save(frame)
                attachments.append(frame)
            if (len(durations) != row["frame_count"] or durations != row["durations_ms"]
                    or loop != row["loop"]):
                raise ValueError(f"Reference timing mismatch for {row['id']}")
        else:
            loop = None
            attachments.append(path)
    return dict(role=row.get("reference_mode", "gif_edit"), input_path=row["input_path"],
                sha256=digest, first_attachment=start, last_attachment=len(attachments),
                source_count=len(attachments) - start + 1, durations_ms=durations, loop=loop)


def score(task, judgments, n, *, dimension=None):
    criteria = [c["criterion_id"] for c in task["criteria"]]
    if sorted(j["criterion_id"] for j in judgments) != sorted(criteria) or len(set(criteria)) != len(criteria):
        raise ValueError("Reference criterion IDs do not match")
    frame_counts = {"evidence_frames": n}
    if "source_count" in task:
        frame_counts["source_frames"] = task["source_count"]
    for j in judgments:
        if j["rating"] not in POINTS or not j["observation"].strip():
            raise ValueError("Invalid reference rating or observation")
        if dimension == "R5":
            if len(j["evidence_frames"]) < min(n, 2):
                raise ValueError("R5 needs a comparison across output frames")
            if n == 1 and j["rating"] != "unmet":
                raise ValueError("Cross-frame consistency requires at least two delivered frames")
        for key, count in frame_counts.items():
            indices = j[key]
            if not indices or len(set(indices)) != len(indices) or any(type(i) != int or not 1 <= i <= count for i in indices):
                raise ValueError(f"Invalid {key} in {j['criterion_id']}")
    return 100 * mean(POINTS[j["rating"]] for j in judgments)
