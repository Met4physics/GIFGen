"""Find the largest subset of requested GIF events supported in the required order."""
from itertools import combinations


def evidence_by_event(events, judgments, frame_count):
    ids = [e["criterion_id"] for e in events]
    if frame_count < 1 or not events or len(set(ids)) != len(ids):
        raise ValueError("Invalid frame count or event rubric")
    if sorted(j["criterion_id"] for j in judgments) != sorted(ids):
        raise ValueError("Return exactly one S2 judgment for every event")
    evidence = {}
    for judgment in judgments:
        frames = judgment["evidence_frames"]
        if (not judgment["observation"].strip() or len(frames) != len(set(frames)) or
                any(type(f) is not int or not 1 <= f <= frame_count for f in frames)):
            raise ValueError("Invalid S2 evidence")
        evidence[judgment["criterion_id"]] = sorted(frames)
    return evidence


def predecessors(events):
    # Preserve implied order between surviving events when a middle event is missing.
    ancestors = []
    for index, event in enumerate(events):
        relations = {}
        for key, strict in (("earlier", True), ("earlier_or_same", False)):
            for number in event[key]:
                parent = number - 1
                if not 0 <= parent < index:
                    raise ValueError("S2 predecessors must be in topological order")
                relations[parent] = relations.get(parent, False) or strict
                for earlier, was_strict in ancestors[parent].items():
                    relations[earlier] = relations.get(earlier, False) or strict or was_strict
        ancestors.append(relations)
    return ancestors


def score(rubric, judgments, frame_count):
    events = rubric["events"]
    evidence = evidence_by_event(events, judgments, frame_count)
    ancestors = predecessors(events)
    candidates = []
    for event in events:
        hits = evidence[event["criterion_id"]]
        anchor = event["anchor"]
        if anchor == "first":
            hits = [f for f in hits if f == 1]
        elif anchor == "last":
            hits = [f for f in hits if f == frame_count]
        elif anchor == "interior":
            hits = [f for f in hits if 1 < f < frame_count]
        elif anchor != "any":
            raise ValueError(f"Unknown S2 anchor {anchor}")
        candidates.append(hits)

    available = [i for i, hits in enumerate(candidates) if hits]
    best = {}
    for start in range(frame_count if rubric["free_cycle"] else 1):
        # A rotated timeline always contains exactly one copy of each source frame.
        timeline = [sorted((f-1-start) % frame_count for f in hits) for hits in candidates]
        for size in range(len(available), len(best), -1):
            for subset in combinations(available, size):
                matched = {}
                for index in subset:
                    earliest = max((matched[p] + strict for p, strict in ancestors[index].items()
                                    if p in matched), default=0)
                    position = next((t for t in timeline[index] if t >= earliest), None)
                    if position is None:
                        break
                    matched[index] = position
                else:
                    best = {i:(t+start) % frame_count + 1 for i,t in matched.items()}
                    break
            if len(best) == size:
                break
        if len(best) == len(available):
            break
    details = []
    for i, event in enumerate(events):
        cid = event["criterion_id"]
        if i in best:
            status = "matched"
        elif not evidence[cid]:
            status = "absent"
        elif not candidates[i]:
            status = "wrong_anchor"
        else:
            status = "order_conflict"
        details.append(dict(criterion_id=cid, status=status, matched_frame=best.get(i)))
    return dict(s2=100*len(best)/len(events), matched=len(best), event_count=len(events), events=details)
