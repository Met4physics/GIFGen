"""Build one joint prompt and validate the structured judgments for a delivered GIF."""
import json

from .metrics.h1_frame_budget import score as h1_score, slot_frames
from .metrics.s2_event_order import evidence_by_event
from .metrics.s3_cropping import validate_extraction_verdicts
from .metrics.reference_adherence import score as reference_score

RATING = {"type": "string", "enum": ["full", "partial", "unmet"]}


def obj(**keys):
    return dict(type="object", properties=keys, required=list(keys), additionalProperties=False)


def array(item):
    return {"type": "array", "items": item}


S = {"type": "string"}
I = {"type": "integer"}
M5_SCHEMA = obj(
    faults=array(obj(end_frame=I, kind={"type": "string", "enum": ["jump_or_reset", "backstep", "freeze"]}, evidence=S)),
    observation=S,
    region_xyxy_1000=array(I),
)


def format_rubric(note):
    """Print each criterion or event on its own line, as in Appendix B.3."""
    fields = []
    for key, value in note.items():
        if key in ("criteria", "events") and value:
            items = (json.dumps(item, ensure_ascii=False) for item in value)
            text = "[\n " + ",\n ".join(items) + "]"
        else:
            text = json.dumps(value, ensure_ascii=False)
        fields.append(f"{json.dumps(key)}: {text}")
    return "{" + ", ".join(fields) + "}"


def prepare(bank, cid, delays, *, source_geometry=None, reference=None, output_loop=None):
    case = bank["cases"][cid]
    n = len(delays)
    attachments = f"Attachments 1 through {n} are the decoded frames in playback order."
    crop_metric = "S3"
    if case["tasks"].get(crop_metric, {}).get("source") == "generated_sheet":
        if source_geometry is None:
            raise ValueError(f"{crop_metric} requires the original generated sheet and crop metadata")
        attachments += f" Attachment {n+1} is the generated sprite sheet, used only for {crop_metric} attribution."
    header = (f"Evaluate the GIF for {cid}. {attachments} "
              f"Display durations in ms in the same order: {delays}. "
              "Return a separate judgment under each requested dimension key. Apply that dimension's own "
              "anchors and cite original frame indices. Use only these images and the original request. "
              "Do not call tools.\n\nOriginal request:\n" + case["prompt"])
    if case["tasks"].keys() & {"R1", "R2"}:
        if not reference or any(reference["source_count"] != note["source_count"]
                                for dim, note in case["tasks"].items() if dim in ("R1", "R2")):
            raise ValueError(f"Missing or mismatched source reference for {cid}")
        start, end = reference["first_attachment"], reference["last_attachment"]
        if reference["role"] == "gif_edit":
            timing = ("match" if delays == reference["durations_ms"] else "differ")
            source_description = (f"Attachments {start} through {end} are the frozen input GIF in playback order. "
                                  f"Source frame durations in ms: {reference['durations_ms']}. "
                                  f"The source and output frame-duration lists {timing}. "
                                  f"GIF loop metadata (null = play once, 0 = repeat forever): "
                                  f"source {json.dumps(reference['loop'])}, output {json.dumps(output_loop)}.")
        else:
            source_description = f"Attachment {start} is the original still image ({reference['role']} guidance)."
        header += ("\n\nReference inputs for R judgments. " + source_description +
                   " Number source frames and output frames separately, each starting at 1.")
    sections = [header]
    schemas = {}
    for dim, note in case["tasks"].items():
        label = {"M1": "Fixed-camera stability", "M2": "Requested camera motion",
                 "M3": "Dynamic background control", "M4": "Subject and local motion",
                 "M5": "Motion continuity", "M6": "Loop junction continuity",
                 "S1": "Frame-budget adaptation", "S2": "Event completeness and ordering",
                 crop_metric: "Frame cropping quality", "R1": "Reference adherence", "R2": "Edit success",
                 "R4": "Photorealistic fidelity", "R5": "Cross-frame visual consistency",
                 "H1": "Frame-budget completion"}
        heading = f"{dim} — {label[dim]}"
        # The original request above already includes every literal expansion target.
        prompt_note = {k: v for k, v in note.items() if k != "targets"} if dim == "H1" else note
        if dim == "M5" and note.get("per_transition_verdicts"):
            prompt_note = {k: v for k, v in note.items() if k != "per_transition_verdicts"}
        sections.extend([heading, bank["dimension_instructions"][dim], format_rubric(prompt_note)])
        if dim == "M1":
            boxes = array(obj(name=S, xyxy_1000={**array(I), "minItems": 4, "maxItems": 4}))
            schemas[dim] = obj(id=S, regions={**boxes, "minItems": 1, "maxItems": 5})
        elif dim == "M5":
            region = ("Give an observation and a bounding box for the entire motion path in normalized "
                      "0..1000 coordinates, or [0,0,1000,1000] for whole scope.")
            if note.get("per_transition_verdicts"):
                count = n - 1
                verdict = {"type": "string", "enum": ["pass", "fault"]}
                schemas[dim] = obj(verdicts={**array(verdict), "minItems": count, "maxItems": count},
                                   **M5_SCHEMA["properties"])
                sections.append(f"Return {count} entries in verdicts. " + region)
            else:
                schemas[dim] = M5_SCHEMA
                sections.append("Return faults for internal boundaries only. end_frame is the one-based second "
                                "frame of that transition. " + region)
        elif dim == "M6":
            if n == 1:
                sections.append("The only decoded image is frame 1. Evaluate the requested cycle using "
                                "that displayed image at both sides of the join.")
            else:
                sections.append(f"Inspect the cyclic window with original indices {n-1}, {n}, 1, 2. "
                                f"Rate only the {n} to 1 join and cite the visible motion in evidence.")
            schemas[dim] = obj(rating=RATING,evidence=S)
        elif dim == "H1":
            mapping = slot_frames(note["slots"], note["slot_ms"], delays)
            sections.append("Requested slot to decoded output frame, starting at slot 1: "
                            + json.dumps(mapping) + ". Return slot, output_frame, rating and a short observation.")
            visible = sum(frame is not None for frame in mapping)
            judgments = array(obj(slot=I, output_frame=I, rating=RATING, observation=S))
            schemas[dim] = obj(judgments={**judgments, "minItems": visible, "maxItems": visible})
        elif dim in ("R1", "R2"):
            ids = [c["criterion_id"] for c in note["criteria"]]
            schemas[dim] = obj(judgments=array(obj(criterion_id={"type":"string","enum":ids}, rating=RATING,
                                                   source_frames=array(I), evidence_frames=array(I), observation=S)))
        elif dim == "S2":
            ids = [e["criterion_id"] for e in note["events"]]
            schemas[dim] = obj(judgments=array(obj(criterion_id={"type":"string","enum":ids},
                                                   evidence_frames=array(I), observation=S)))
        elif dim == "S3":
            sections.append("Actual extraction geometry, in sheet pixels. Boxes are in row-major order, "
                            "with right and bottom exclusive. " + json.dumps(source_geometry))
            source_fields = dict(origin={"type": "string", "enum": ["extraction"]}, sheet_evidence=S)
            defect = obj(frames=array(I), edges=array({"type":"string","enum":["top","bottom","left","right"]}),
                         severity={"type":"string","enum":["minor","major"]},
                         kind={"type":"string","enum":["content_clipped","framing_shift","edge_contamination"]},
                         comparison_frames=array(I), observation=S, **source_fields)
            fields = dict(defects=array(defect))
            if note.get("per_frame_verdicts"):
                verdict = {"type": "string", "enum": ["extraction", "pass"]}
                fields["verdicts"] = {**array(verdict), "minItems": n, "maxItems": n}
            schemas[dim] = obj(**fields)
        else:
            ids = [x["criterion_id"] for x in note["criteria"]]
            evidence = array(I)
            if dim == "R5":
                if cid.startswith("long_sequence_"):
                    sections.append("Compare temporally distant views of the same visible feature. Cite the "
                                    "earliest and latest comparable views when they support the judgment.")
                evidence.update(minItems=min(n, 2), maxItems=n)
            schemas[dim] = obj(judgments=array(obj(criterion_id={"type":"string","enum":ids},
                                                    rating=RATING, evidence_frames=evidence, observation=S)))
    return "\n\n".join(sections), obj(**schemas)


def valid_box(box):
    return (len(box)==4 and all(type(v) is int for v in box)
            and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)


def validate(cid, tasks, answer, n, *, durations_ms=None):
    if tasks.keys() != answer.keys():
        raise ValueError(f"Incomplete dimension coverage for {cid}")
    for dim, item in answer.items():
        if dim == "M1":
            regions = item["regions"]
            valid_regions = 1 <= len(regions) <= 5 and set(item) == {"id", "regions"}
            ok = (item["id"] == cid and valid_regions
                  and all(r["name"].strip() and valid_box(r["xyxy_1000"]) for r in regions))
        elif dim == "M5":
            ends = [f["end_frame"] for f in item["faults"]]
            ok = (len(ends)==len(set(ends)) and all(2<=i<=n for i in ends)
                  and all(f["evidence"].strip() for f in item["faults"]) and item["observation"].strip()
                  and valid_box(item["region_xyxy_1000"]))
            if tasks[dim].get("per_transition_verdicts"):
                fault_ends = set(ends)
                expected = ["fault" if end in fault_ends else "pass" for end in range(2, n + 1)]
                ok = ok and item.get("verdicts") == expected
            if tasks[dim]["region_scope"] == "whole":
                item["region_xyxy_1000"] = [0,0,1000,1000]
        elif dim == "M6":
            ok = bool(item["evidence"].strip())
        elif dim == "H1":
            if durations_ms is None or len(durations_ms) != n:
                raise ValueError("H1 validation requires decoded frame durations")
            h1_score(tasks[dim], item["judgments"], durations_ms)
            ok = True
        elif dim in ("R1", "R2", "R4", "R5"):
            reference_score(tasks[dim], item["judgments"], n, dimension=dim)
            ok = True
        elif dim == "S2":
            evidence_by_event(tasks[dim]["events"], item["judgments"], n)
            ok = True
        elif dim == "S3":
            validate_extraction_verdicts(item, n)
            ok = True
        else:
            judgments = item["judgments"]
            ids = [c["criterion_id"] for c in tasks[dim]["criteria"]]
            ok = (sorted(j["criterion_id"] for j in judgments)==sorted(ids)
                  and all(j["observation"].strip() and len(set(j["evidence_frames"])) >= (1 if dim=="M2" else min(2,n))
                          and all(1<=i<=n for i in j["evidence_frames"]) for j in judgments))
        if not ok:
            raise ValueError(f"Invalid {dim} judgment for {cid}")
