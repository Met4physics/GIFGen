"""Validate S3 edge evidence and compute display-time-weighted frame quality."""

POINTS = {"pass": 1.0, "minor": 0.5, "major": 0.0}
EDGES = {"top", "bottom", "left", "right"}
KINDS = {"content_clipped", "framing_shift", "edge_contamination"}


def frame_ratings(defects, n):
    ratings = ["pass"] * n
    for defect in defects:
        frames = defect["frames"]
        edges = defect["edges"]
        refs = defect["comparison_frames"]
        severity = defect["severity"]
        if (not frames or len(set(frames)) != len(frames) or not edges or
                not set(edges) <= EDGES or defect["kind"] not in KINDS or
                severity not in ("minor", "major") or not defect["observation"].strip() or
                any(type(i) is not int or not 1 <= i <= n for i in frames + refs)):
            raise ValueError("Invalid S3 defect evidence")
        if defect["kind"] == "framing_shift" and not any(abs(f-r) == 1 for f in frames for r in refs):
            raise ValueError("A framing shift requires an adjacent comparison frame")
        for i in frames:
            if POINTS[severity] < POINTS[ratings[i-1]]:
                ratings[i-1] = severity
    return ratings



def validate_extraction_verdicts(item, n):
    defects = item["defects"]
    if any(d.get("origin") != "extraction" or not d.get("sheet_evidence", "").strip() for d in defects):
        raise ValueError("Each S3 defect requires an extraction finding and source-sheet evidence")
    expected = ["pass" if rating == "pass" else "extraction" for rating in frame_ratings(defects, n)]
    if item.get("verdicts") != expected:
        raise ValueError("S3 requires one ordered verdict per frame matching the reported defects")


def score(defects, durations):
    if not durations or any(d < 0 for d in durations):
        raise ValueError("Invalid GIF frame durations")
    ratings = frame_ratings(defects, len(durations))
    weights = durations if sum(durations) else [1] * len(durations)
    quality = sum(POINTS[r] * w for r, w in zip(ratings, weights)) / sum(weights)
    return dict(s3=100*quality, ratings=ratings)
