"""Prepare one request per GIF and reduce the matched judgments."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from statistics import mean
from tempfile import TemporaryDirectory

from PIL import Image

from .astra import invoke, write
from .metrics.reference_adherence import attach_source, checked_source
from .protocol import prepare, validate
from .scores import scores_for_case, setup_bim
from .selection import select_case, subset_ids


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


INSTRUCTIONS = load(Path(__file__).with_name("instructions.json"))
METRICS = (*INSTRUCTIONS, "H4")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def load_bank(root):
    path = root / "benchmark.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Supply the external dataset directory with --data.")
    bank = load(path)
    cases = bank.get("cases")
    if bank.get("version") != "gifgen-bench-v1" or not isinstance(cases, dict) or not cases:
        raise ValueError("Expected a gifgen-bench-v1 manifest with a nonempty cases object")
    for cid, case in cases.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", cid):
            raise ValueError(f"Invalid case identifier {cid!r}")
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"Missing request for {cid}")
        tasks = case.get("tasks")
        if not isinstance(tasks, dict) or not tasks or tasks.keys() - INSTRUCTIONS.keys():
            raise ValueError(f"Unknown or missing metrics for {cid}")
        if "S3" in tasks and tasks["S3"] != {"source": "generated_sheet", "per_frame_verdicts": True}:
            raise ValueError(f"Expected the per-frame S3 protocol for {cid}")
        if "M5" in tasks and not tasks["M5"].get("per_transition_verdicts"):
            raise ValueError(f"Expected the per-transition M5 protocol for {cid}")
    return {"cases": cases, "dimension_instructions": INSTRUCTIONS}


def read_sheet(directory, delays, gif_hash):
    sheet = directory / "sprite_sheet.png"
    meta = load(directory / "crop.json")
    if checksum(sheet) != meta["sheet_sha256"] or gif_hash != meta["gif_sha256"]:
        raise ValueError("Crop record does not match the GIF and sheet")
    with Image.open(sheet) as im:
        w, h = im.size
        if im.format != "PNG" or im.n_frames != 1 or [w, h] != meta["size"]:
            raise ValueError("Expected one PNG matching the recorded sheet dimensions")
        im.verify()
    rows, cols, boxes = meta["rows"], meta["columns"], meta["boxes"]
    if (any(type(v) is not int or v <= 0 for v in (rows, cols)) or not 0 < len(boxes) <= rows*cols
            or any(len(box) != 4 or any(type(x) is not int for x in box)
                   or not 0 <= box[0] < box[2] <= w or not 0 <= box[1] < box[3] <= h for box in boxes)):
        raise ValueError("Invalid row-major sheet geometry")
    geometry = {key: meta[key] for key in ("size", "rows", "columns", "boxes")}
    if meta.get("encoded_durations_ms") is not None and meta["encoded_durations_ms"] != delays:
        raise ValueError("Crop record does not match the decoded timeline")
    if len(boxes) != len(delays):
        ms = meta.get("source_frame_ms")
        if (type(ms) is not int or ms <= 0 or meta.get("encoded_durations_ms") != delays
                or any(d % ms for d in delays) or sum(delays) != len(boxes) * ms):
            raise ValueError("Merged GIF frames require a complete source timeline")
        first, groups = 1, []
        for duration in delays:
            stop = first + duration // ms
            groups.append(list(range(first, stop)))
            first = stop
        geometry["one_based_crop_boxes_per_decoded_frame"] = groups
    return sheet, geometry


def judge(args, bank, cid, frames, scratch, delays, loop):
    case = bank["cases"][cid]
    tasks = case["tasks"]
    directory = args.submissions / cid
    dest = args.output / "judges" / cid
    dest.mkdir(exist_ok=True, parents=True)
    result_path = dest / "result.json"
    attachments = list(frames)
    signature = {"gif_sha256": checksum(directory / "animation.gif")}
    geometry = reference = None
    if "S3" in tasks:
        sheet, geometry = read_sheet(directory, delays, signature["gif_sha256"])
        attachments.append(sheet)
        signature["sheet_sha256"] = checksum(sheet)
    if tasks.keys() & {"R1", "R2"}:
        source = case.get("reference", {})
        if source.get("id") != cid:
            raise ValueError("Missing frozen reference")
        reference = attach_source(source, args.data, scratch, attachments)
        signature["reference_sha256"] = reference["sha256"]
        if any(tasks[d]["reference_sha256"] != reference["sha256"] for d in ("R1", "R2") if d in tasks):
            raise ValueError("Reference and rubric hashes differ")
    prompt, schema = prepare(bank, cid, delays, source_geometry=geometry, reference=reference, output_loop=loop)
    signature["request_sha256"] = sha256(prompt.encode()).hexdigest()
    manifest = dict(reference=reference, output_count=len(frames), output_durations_ms=delays,
                    output_loop=loop, sheet_attachment=len(frames)+1 if geometry else None,
                    sha256_in_attachment_order=[checksum(p) for p in attachments])
    request = dest / "request.txt"
    if request.exists() and (request.read_text() != prompt or
                             load(dest / "attachments.json") != manifest or load(dest / "schema.json") != schema):
        raise ValueError("Inputs or protocol changed. Use a fresh output directory.")
    if not request.exists():
        write(dest / "attachments.json", manifest)
        write(dest / "schema.json", schema)
        request.write_text(prompt)
    if args.export_images:
        folder = dest / "images"
        folder.mkdir(exist_ok=True)
        for j, path in enumerate(attachments, 1):
            shutil.copyfile(path, folder / f"{j:03}{path.suffix.lower()}")
    if args.mode == "prepare":
        return None

    def check(answer):
        from jsonschema import Draft202012Validator
        errors = Draft202012Validator(schema).iter_errors(answer)
        error = next(errors, None)
        if error:
            raise ValueError(f"Judge schema mismatch at {error.json_path}: {error.message}")
        validate(cid, tasks, answer, len(frames), durations_ms=delays)

    if result_path.exists():
        result = load(result_path)
        if (result["id"] != cid or result["durations_ms"] != delays
                or any(result.get(k) != v for k, v in signature.items())):
            raise ValueError("Saved judgment differs from current input")
        check(result["judgments"])
        return result
    if args.mode == "reduce":
        answer = load(dest / "answer.json")
        check(answer)
        backend = "external"
    else:
        backend = "astra"
        for attempt in range(3):
            try:
                answer = invoke(prompt, attachments, schema)
                check(answer)
                break
            except (RuntimeError, ValueError, KeyError):
                if attempt == 2:
                    raise
    result = dict(id=cid, backend=backend, **signature, durations_ms=delays, judgments=answer)
    write(result_path, result)
    return result


def evaluate(args, bank, selected, cid, bim):
    directory = args.submissions / cid
    gif = directory / "animation.gif"
    sheet = (directory / "sprite_sheet.png").is_file()
    if sheet != (directory / "crop.json").is_file():
        raise ValueError("Supply both sprite_sheet.png and crop.json for extraction scoring")
    case = bank["cases"][cid]
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        with Image.open(gif) as im:
            if im.format != "GIF":
                raise ValueError("Expected an animated GIF")
            tasks, na, h4 = select_case(case["tasks"], selected, sheet, im.size, args.exclude_metrics)
            row = dict(id=cid, judge_keys=list(tasks), scores={d: None for d in na if d in selected},
                       not_applicable={d: {"status": "N/A", "reason": why} for d, why in na.items() if d in selected})
            if h4:
                row["H4"] = h4
            if not tasks:
                return row
            loop = im.info.get("loop")
            frames, delays = [], []
            for j in range(im.n_frames):
                im.seek(j)
                path = scratch / f"frame_{j+1:02}.png"
                im.convert("RGB").save(path)
                frames.append(path)
                delays.append(im.info.get("duration", 0))
        if min(delays) <= 0:
            raise ValueError("GIF frames must have positive display durations")
        if "M5" in tasks and len(delays) < 3:
            raise ValueError("M5 requires at least three decoded frames")
        if "M6" in tasks and (len(delays) < 4 or loop != 0):
            raise ValueError("M6 requires an infinitely looping GIF with at least four decoded frames")
        subset = dict(bank, cases={cid: dict(case, tasks=tasks)})
        result = judge(args, subset, cid, frames, scratch, delays, loop)
    if result:
        scores, details = scores_for_case(cid, tasks, result, gif, bim, args.output)
        row.update(details)
        row["scores"].update({d: v for d, v in scores.items() if d in selected})
        if h4 and "S3" in scores:
            h4["crop"].update(status="scored", score=scores["S3"])
    return row


def summarize(rows, selected):
    groups = {}
    for dim in selected:
        values = [r["scores"][dim] for r in rows if r["scores"].get(dim) is not None]
        missing = sum(dim in r["not_applicable"] for r in rows)
        if values or missing:
            groups[dim] = dict(cases=len(values), not_applicable=missing, mean=mean(values) if values else None)
    means = [v["mean"] for v in groups.values() if v["mean"] is not None]
    return dict(overall=mean(means) if means else None, metric_count=len(means), groups=groups, cases=rows)


def run(args):
    bank = load_bank(args.data)
    subset = getattr(args, "subset", None)
    ids = subset_ids(args.data, bank["cases"], subset) if subset else (args.case or list(bank["cases"]))
    if len(set(ids)) != len(ids) or set(ids) - bank["cases"].keys():
        raise ValueError("Select distinct case IDs from the dataset")
    selected = [d for d in args.metrics if d not in args.exclude_metrics]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one distinct metric")
    # Check all requested references before any remote judgments begin.
    reference_dims = {"R1", "R2"}.intersection(selected)
    if reference_dims:
        for cid in ids:
            entry = bank["cases"][cid]
            if reference_dims.intersection(entry["tasks"]):
                checked_source(entry["reference"], args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(ids=ids, metrics=selected, excluded_metrics=args.exclude_metrics,
                    dataset_sha256=checksum(args.data / "benchmark.json"))
    record = args.output / "protocol.json"
    if record.exists() and load(record) != protocol:
        raise ValueError("Use a separate output directory for a different protocol")
    write(record, protocol)
    bim = None
    if args.mode != "prepare" and "M5" in selected and any("M5" in bank["cases"][c]["tasks"] for c in ids):
        bim = setup_bim(args.bim_model)

    def one(cid):
        try:
            return evaluate(args, bank, selected, cid, bim)
        except Exception as exc:
            raise ValueError(f"{cid}: {exc}") from exc

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, ids))
    if args.mode == "prepare":
        report = dict(cases=rows)
        path = args.output / "applicability.json"
    else:
        report = summarize(rows, selected)
        path = args.output / "scores.json"
    write(path, report)
    print(f"{len(rows)} cases · {path}")
    return report
