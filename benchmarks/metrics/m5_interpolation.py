"""Score decoded GIFs with the fixed community BiM-VFI FP32 export."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_HASH = "54c674520ed7c48da554de9c98bcf116e6cedce74cf49cb523980499ceffbf72"
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def init(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def measure(session, output, cid, source, roi):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with Image.open(source) as gif:
        width, height = gif.size
        frames, delays = [], []
        for index in range(gif.n_frames):
            gif.seek(index)
            frames.append(np.asarray(gif.convert("RGB")).copy())
            delays.append(gif.info["duration"])
    x,y,u,v = roi
    if not (0 <= x < u <= width and 0 <= y < v <= height):
        raise ValueError("Invalid region of motion")
    path = output / "bim" / (cid + ".json")
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["gif_sha256"] == digest and saved["roi_xyxy"] == roi:
            return saved
    padded = []
    for frame in frames:
        arr = frame.transpose(2,0,1)[None].astype(np.float32) / 255
        padded.append(np.ascontiguousarray(np.pad(arr, ((0,0),(0,0),(0,(-height)%64),(0,(-width)%64)))))
    centres = np.cumsum(delays) - np.array(delays) / 2
    errors = []
    for i in range(1,len(frames)-1):
        t = (centres[i]-centres[i-1])/(centres[i+1]-centres[i-1])
        feed = {"DigiartyInputImg0": padded[i-1], "DigiartyInputImg1": padded[i+1],
                "DigiartyInputTimestep": np.asarray([t], dtype=np.float32)}
        image = session.run(None, feed)[0][0,:, :height,:width].transpose(1,2,0)
        prediction = (255 * np.clip(image,0,1)).astype(np.uint8)
        diff = np.abs(prediction.astype(np.int16) - frames[i])
        errors.append(dict(frame=i+1, t=float(t), roi_mae=float(diff[y:v,x:u].mean()), full_mae=float(diff.mean())))
    result = dict(id=cid, gif_sha256=digest, roi_xyxy=roi, frames=len(frames),
                  by_frame=errors, roi_mae=mean(e["roi_mae"] for e in errors))
    write(path, result)
    return result
