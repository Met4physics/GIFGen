"""Measure camera motion from fixed landmarks on decoded grayscale frames."""
import cv2 as cv
import numpy as np


def landmark_points(frame, regions):
    points, labels = [], []
    for index, region in enumerate(regions):
        x0, y0, x1, y1 = region["xyxy_pixels"]
        mask = np.zeros_like(frame)
        mask[y0:y1, x0:x1] = 255
        corners = cv.goodFeaturesToTrack(frame, 25, 0.02, 3, mask=mask)
        if corners is not None:
            points.extend(corners.reshape(-1, 2))
            labels.extend([index] * len(corners))
    return np.asarray(points, dtype=np.float32).reshape(-1, 2), np.asarray(labels)


def fit_pose(first, frame, points, labels, **flow_options):
    diagonal = np.hypot(*frame.shape)
    tolerance = max(1.0, diagonal * 0.002)
    # Register to the annotated first frame to avoid accumulating tracker drift.
    tracked, ok, _ = cv.calcOpticalFlowPyrLK(first, frame, points, None, **flow_options)
    backward, back_ok, _ = cv.calcOpticalFlowPyrLK(frame, first, tracked, None, **flow_options)
    good = ok.ravel().astype(bool) & back_ok.ravel().astype(bool)
    good &= np.linalg.norm(backward - points, axis=1) <= tolerance
    if np.count_nonzero(good) < 6:
        return None
    src, dst = points[good], tracked[good]
    transform, mask = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC,
                                                 ransacReprojThreshold=tolerance * 1.5)
    if transform is None:
        return None
    keep = mask.ravel().astype(bool)
    if keep.sum() < 6 or keep.mean() < 0.6:
        return None
    centers = [np.mean(src[keep & (labels[good] == label)], axis=0)
               for label in np.unique(labels[good][keep]) if np.sum(keep & (labels[good] == label)) >= 2]
    if len(centers) < 2:
        return None
    centers = np.asarray(centers)
    if np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=2)) < diagonal * 0.15:
        return None
    return np.vstack([transform, [0, 0, 1]])


def retry_pose(first, frame, points, labels):
    # Smaller windows sample less surrounding content near a stationary landmark.
    fine = fit_pose(first, frame, points, labels, winSize=(9, 9), maxLevel=1)
    if fine is None:
        return None
    coarse = fit_pose(first, frame, points, labels, winSize=(15, 15), maxLevel=1)
    if coarse is None:
        return None
    h, w = first.shape
    corners = np.array([[0, 0, 1], [w-1, 0, 1], [0, h-1, 1], [w-1, h-1, 1]])
    disagreement = np.linalg.norm(corners @ (fine - coarse)[:2].T, axis=1)
    if disagreement.max() > 0.0015 * np.hypot(h, w):
        return None
    return fine


def dense_pose(first, frame, regions):
    """Estimate a similarity transform from the median flow within each landmark."""
    h, w = first.shape
    flow = cv.calcOpticalFlowFarneback(first, frame, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    texture = cv.cornerMinEigenVal(first, blockSize=3)
    centers, shifts = [], []
    for region in regions:
        x, y, u, v = region["xyxy_pixels"]
        strength = texture[y:v, x:u]
        mask = strength >= np.percentile(strength, 75)
        yy, xx = np.nonzero(mask)
        centers.append([x + np.median(xx), y + np.median(yy)])
        shifts.append(np.median(flow[y:v, x:u][mask], axis=0))
    centers = np.array(centers)
    shifts = np.array(shifts)
    # Fit scale and rotation from widely spaced pairs. One region supplies translation.
    ratios = []
    for i, center in enumerate(centers):
        for j in range(i):
            offset = complex(*(center - centers[j]))
            if abs(offset) >= 0.15 * np.hypot(h, w):
                ratios.append(1 + complex(*(shifts[i] - shifts[j])) / offset)
    scale = complex(np.median([z.real for z in ratios]), np.median([z.imag for z in ratios])) if ratios else 1+0j
    if abs(scale) < 0.05:
        scale = 1+0j
    rotation = np.array([[scale.real, -scale.imag], [scale.imag, scale.real]])
    pose = np.eye(3)
    pose[:2, :2] = rotation
    pose[:2, 2] = np.median(centers + shifts - centers @ rotation.T, axis=0)
    return pose


def measure(frames, regions, *, retry_missing=True, estimate_missing=True):
    if not regions and not estimate_missing:
        return {"status": "no_anchor", "m1": None}
    if not regions:
        # Use four corner patches when no landmarks are supplied.
        h, w = frames[0].shape
        dw, dh = max(1, w//5), max(1, h//5)
        regions = [{"xyxy_pixels": [x, y, x+dw, y+dh]}
                   for x in (0, w-dw) for y in (0, h-dh)]
        use_sparse = False
    else:
        use_sparse = True
    points, labels = landmark_points(frames[0], regions)
    use_sparse = use_sparse and len(points) >= 6 and len(np.unique(labels)) >= 2
    if not use_sparse and not estimate_missing:
        return {"status": "insufficient_features", "m1": None}
    poses = [np.eye(3)] + [fit_pose(frames[0], f, points, labels) if use_sparse else None for f in frames[1:]]
    recovered = []
    if retry_missing and use_sparse:
        for i, pose in enumerate(poses):
            if pose is None:
                poses[i] = retry_pose(frames[0], frames[i], points, labels)
                if poses[i] is not None:
                    recovered.append(i + 1)
    retry_info = {"recovered_frames": recovered} if recovered else {}
    missing = [i + 1 for i, pose in enumerate(poses) if pose is None]
    if missing and not estimate_missing:
        return {"status": "incomplete_track", "unregistered_frames": missing, "m1": None, **retry_info}
    if missing:
        for index in missing:
            poses[index-1] = dense_pose(frames[0], frames[index-1], regions)
        retry_info["estimated_frames"] = missing
    h, w = frames[0].shape
    grid = np.array([[x, y, 1] for x in np.linspace(0, w - 1, 5) for y in np.linspace(0, h - 1, 5)])

    def displacement(pose):
        delta = grid @ pose[:2].T - grid[:, :2]
        return 100 * np.sqrt(np.mean(np.sum(delta ** 2, axis=1))) / np.hypot(h, w)

    steps = [displacement(b @ np.linalg.inv(a)) for a, b in zip(poses, poses[1:])]
    jitter = float(np.percentile(steps, 95))
    drift = max(displacement(p) for p in poses)
    # Both measurements are percentages of the image diagonal.
    m1 = 100 * max(0.0, 1 - max(jitter / 1.0, drift / 2.0))
    return {"status": "estimated" if missing else "measured", "jitter_p95_pct": jitter, "drift_max_pct": drift,
            "step_pct": steps, "m1": m1, **retry_info}
