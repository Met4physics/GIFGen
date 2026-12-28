"""Measure the two timing-aware loop seam anomalies on decoded GIF frames."""
import math

import cv2
import numpy as np
from PIL import Image


def measure(path):
    color, gray, delays = [], [], []
    with Image.open(path) as gif:
        n = gif.n_frames
        if n < 4 or gif.info.get("loop") != 0:
            raise ValueError(f"Expected an infinitely looping GIF with at least four frames: {path}")
        for i in (n-2, n-1, 0, 1):
            gif.seek(i)
            rgb = gif.convert("RGB")
            color.append(np.asarray(rgb, dtype=np.float32))
            reduced = rgb.convert("L")
            reduced.thumbnail((256, 256), Image.Resampling.BICUBIC)
            gray.append(np.asarray(reduced))
            delays.append(gif.info["duration"])
    if min(delays) <= 0:
        raise ValueError(f"Nonpositive display time: {delays}")
    delta_ms = [(a+b)/2 for a,b in zip(delays,delays[1:])]
    rates = [float(np.mean(np.abs(a-b)))/dt for a,b,dt in zip(color,color[1:],delta_ms)]
    frame_error = abs(math.log((rates[1]+.001)/((rates[0]+rates[2])/2+.001)))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    changes = []
    for j in (1,2):
        previous = dis.calc(gray[j], gray[j-1], None) * (1000/delta_ms[j-1])
        following = dis.calc(gray[j], gray[j+1], None) * (1000/delta_ms[j])
        strength = np.linalg.norm(previous, axis=2) + np.linalg.norm(following, axis=2)
        mask = strength >= np.percentile(strength,90)
        changes.append(float(np.linalg.norm(previous+following,axis=2)[mask].mean()))
    return dict(frames=n, window=[n-1,n,1,2], window_ms=delays, rgb_rates=rates, frame_error=frame_error,
                velocity_changes=changes, flow_error=sum(changes)/2)


def quality(error, low, high):
    if not high > low:
        raise ValueError(f"Invalid calibration anchors: {low}, {high}")
    return 100 * min(1., max(0., (high-error)/(high-low)))
