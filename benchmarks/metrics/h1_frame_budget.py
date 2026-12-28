"""Map requested frame slots to GIF display time and score their visual judgments."""
from bisect import bisect_right
from itertools import accumulate

CREDIT = {"full": 1, "partial": 0.5, "unmet": 0}


def slot_frames(slots, slot_ms, delays):
    if slots <= 0 or slot_ms <= 0 or any(type(ms) is not int or ms < 0 for ms in delays):
        raise ValueError("Expected positive requested timing and nonnegative GIF durations")
    ends = [2 * ms for ms in accumulate(delays)]
    mapping = []
    for i in range(slots):
        index = bisect_right(ends, (2 * i + 1) * slot_ms)
        mapping.append(index + 1 if index < len(ends) else None)
    return mapping


def score(note, judgments, delays):
    count, ms = note["slots"], note["slot_ms"]
    mapping = slot_frames(count, ms, delays)
    expected = [(i, frame) for i, frame in enumerate(mapping, 1) if frame is not None]
    if len(judgments) != len(expected):
        raise ValueError("Expected one H1 judgment per visible slot")
    credits = [0.0] * count
    for judgment, (slot, frame) in zip(judgments, expected):
        if (type(judgment["slot"]) is not int or judgment["slot"] != slot
                or type(judgment["output_frame"]) is not int or judgment["output_frame"] != frame
                or judgment["rating"] not in CREDIT or not judgment["observation"].strip()):
            raise ValueError(f"Invalid H1 evidence or rating at slot {slot}")
        credits[slot - 1] = CREDIT[judgment["rating"]]
    timing = dict(requested_slots=count, requested_frame_ms=ms, decoded_frames=len(delays),
                  decoded_durations_ms=list(delays), requested_total_ms=count * ms,
                  delivered_total_ms=sum(delays), count_match=len(delays) == count,
                  frame_durations_match=list(delays) == [ms] * count, total_duration_match=sum(delays) == count * ms,
                  slot_to_output_frame=mapping, missing_slots=count - len(expected))
    return dict(h1=100 * sum(credits) / count, slot_credits=credits, timing=timing)
