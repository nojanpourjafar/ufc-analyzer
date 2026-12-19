"""Local, experimental overlays for authorized constant-frame-rate video.

Initialize two distinct boxes in A,B order. Loss of identity is permanent until
a human reinitializes on a new clip. Tracking scores quantify feature retention,
not calibrated identities. The only output is an annotation sidecar.
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

LABELS = (
    "standing exchange",
    "clinch",
    "takedown attempt",
    "takedown",
    "ground control",
    "guard",
    "half guard",
    "side control",
    "mount",
    "back control",
    "submission attempt",
    "reversal",
    "knockdown",
    "unknown",
)


def inside(box, width, height):
    x, y, w, h = box
    return x >= 0 and y >= 0 and w >= 8 and h >= 8 and x + w <= width and y + h <= height


def overlap(a, b):
    left = np.maximum(a[:2], b[:2])
    right = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    intersection = np.prod(np.maximum(right - left, 0))
    return float(intersection / (np.prod(a[2:]) + np.prod(b[2:]) - intersection))


def transport(before, after, box):
    """Forward/backward feature consistency, then median translation in pixels."""
    import cv2

    x, y, w, h = np.rint(box).astype(int)
    corners = cv2.goodFeaturesToTrack(before[y : y + h, x : x + w], 100, 0.02, 4)
    if corners is None or len(corners) < 6:
        return None, 0.0
    corners += np.array([x, y], np.float32)
    moved, ok, error = cv2.calcOpticalFlowPyrLK(before, after, corners, None)
    if moved is None:
        return None, 0.0
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None)
    if back is None:
        return None, 0.0
    valid = (ok & reverse).ravel().astype(bool) & (error.ravel() < 25)
    valid &= np.linalg.norm((back - corners)[:, 0], axis=1) < 1.5
    if valid.sum() < 6:
        return None, 0.0
    flow = (moved - corners)[:, 0]
    median = np.median(flow[valid], axis=0)
    valid &= np.linalg.norm(flow - median, axis=1) < max(2, 0.06 * h)
    quality = float(valid.mean())
    if valid.sum() < 6 or quality < 0.5:
        return None, quality
    result = box.copy()
    result[:2] += np.median(flow[valid], axis=0)
    if not inside(result, after.shape[1], after.shape[0]):
        return None, 0.0
    return result, quality


def mobilenet_features(net, frame):
    """Pooled ImageNet features of ONNX Model Zoo mobilenetv2-7."""
    import cv2

    rgb = cv2.resize(frame, (224, 224))[:, :, ::-1] / 255
    x = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    net.setInput(x.transpose(2, 0, 1)[None].astype("float32"))
    return net.forward("onnx_node!mobilenetv20_features_pool0_fwd").flatten()


def detect_pose(net, frame):
    """COCO YOLO pose ONNX, raw [1,56,N] output, no built-in NMS."""
    import cv2

    h, w = frame.shape[:2]
    scale = 640 / max(h, w)
    image = cv2.resize(frame, (max(1, round(scale * w)), max(1, round(scale * h))))
    y, x = ((640 - s) // 2 for s in image.shape[:2])
    padded = np.full((640, 640, 3), 114, np.uint8)
    padded[y : y + image.shape[0], x : x + image.shape[1]] = image
    net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True))
    raw = net.forward()
    if raw.ndim != 3 or raw.shape[:2] != (1, 56) or not np.isfinite(raw).all():
        raise ValueError("Expected raw YOLO pose [1,56,N]")
    rows = raw[0].T
    keep = rows[rows[:, 4] >= 0.5]
    detections = []
    for r in keep[np.argsort(-keep[:, 4])]:
        box = r[:4].astype(float)
        box[:2] -= box[2:] / 2 + [x, y]
        box /= scale
        if not inside(box, w, h) or any(overlap(box, b) > 0.5 for b, _ in detections):
            continue
        pose = r[5:].reshape(17, 3).astype(float)
        pose[:, :2] = (pose[:, :2] - [x, y]) / scale
        detections.append((box, [p.tolist() if 0.5 <= p[2] <= 1 else None for p in pose]))
    return detections


def associate(boxes, detections):
    """Only accept an unambiguous one-to-one association. Ignore other people."""
    matches = []
    for box in boxes:
        if box is None or not detections:
            matches.append(None)
            continue
        scores = np.array([overlap(box, b) for b, _ in detections])
        i = int(scores.argmax())
        second = np.max(np.delete(scores, i), initial=0)
        matches.append(i if scores[i] >= 0.4 and scores[i] - second >= 0.15 else None)
    if matches[0] is not None and matches[0] == matches[1]:
        return [None, None]
    return matches


def smooth(raw, previous, alpha, threshold):
    p = np.asarray(raw, float).flatten()
    if p.shape != (len(LABELS),) or not np.isfinite(p).all() or min(p) < 0 or not np.isclose(p.sum(), 1):
        raise ValueError("Expected one probability per LABELS entry")
    state = p if previous is None else (1 - alpha) * previous + alpha * p
    return state, LABELS[int(state.argmax())] if state.max() >= threshold else "unknown"


def track(cap, initial, fps, width, height, pose, model, threshold, max_frames):
    import cv2

    previous = state = None
    boxes = list(initial)
    alpha = 1 - math.exp(-1 / (fps * 0.4))
    index = 0
    while max_frames is None or index < max_frames:
        ok, frame = cap.read()
        if not ok:
            if index == 0:
                raise ValueError("Could not decode first frame")
            break
        if frame.shape[:2] != (height, width):
            raise ValueError("Changing frame size requires a new clip")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        old = boxes.copy()
        confidence = [1.0, 1.0]
        if previous is not None:
            for i, box in enumerate(old):
                boxes[i], confidence[i] = transport(previous, gray, box) if box is not None else (None, 0.0)
        skeletons = [None, None]
        if pose is not None:
            detections = detect_pose(pose, frame)
            for i, j in enumerate(associate(boxes, detections)):
                if j is not None:
                    boxes[i], skeletons[i] = detections[j]
        if all(b is not None for b in boxes) and overlap(*boxes) > 0.65:
            boxes = skeletons = [None, None]
            confidence = [0.0, 0.0]
        activity = [
            float(fps * np.linalg.norm(b[:2] - a[:2]) / a[3]) if b is not None else None
            for a, b in zip(old, boxes)
        ]
        label = "unknown"
        if any(b is None for b in boxes):
            state = None
        elif model is not None:
            model.setInput(cv2.dnn.blobFromImage(frame, 1 / 255, (224, 224), swapRB=True))
            state, label = smooth(model.forward(), state, alpha, threshold)
        yield {
            "t": index / fps,
            "boxes": [b.tolist() if b is not None else None for b in boxes],
            "activity": activity,
            "tracking_confidence": confidence,
            "pose": skeletons,
            "label": label,
            "label_score": float(state.max()) if state is not None else None,
        }
        previous = gray
        index += 1


def analyze(source, boxes, out, model=None, threshold=0.75, pose=None, max_frames=None):
    """Stream an atomic JSON sidecar. Use a camera only with an explicit frame cap."""
    import cv2

    if not 0 < threshold <= 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("Invalid threshold or frame cap")
    source = str(source)
    out = Path(out)
    if source.startswith("camera:"):
        if max_frames is None:
            raise ValueError("Specify --max-frames for a camera")
        source = int(source.split(":")[1])
        if source < 0:
            raise ValueError("Invalid camera ID")
    elif not Path(source).is_file() or Path(source).resolve() == out.resolve():
        raise ValueError("Specify a local video and a separate sidecar")
    if out.suffix.lower() != ".json":
        raise ValueError("Output must be a JSON sidecar")
    pose_net = cv2.dnn.readNetFromONNX(str(pose)) if pose else None
    classifier = cv2.dnn.readNetFromONNX(str(model)) if model else None
    cap = cv2.VideoCapture(source)
    temp = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Unreadable video or missing frame rate")
        w, h = (int(cap.get(prop)) for prop in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
        initial = np.asarray(boxes, float)
        if initial.shape != (2, 4) or not all(inside(b, w, h) for b in initial) or overlap(*initial) > 0.65:
            raise ValueError("Need two distinct in-frame x y width height boxes")
        out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=out.parent, delete=False) as fp:
            temp = Path(fp.name)
            header = {"width": w, "height": h, "fps": fps, "experimental": True, "labels": LABELS}
            fp.write(json.dumps(header)[:-1] + ',"frames":[')
            for i, row in enumerate(
                track(cap, initial, fps, w, h, pose_net, classifier, threshold, max_frames)
            ):
                if i:
                    fp.write(",")
                json.dump(row, fp, allow_nan=False)
            fp.write("]}")
        temp.replace(out)
    finally:
        cap.release()
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Local video path or camera:0")
    parser.add_argument("--boxes", nargs=8, type=int, required=True, help="A then B, each x y width height")
    parser.add_argument("--out", type=Path, default=Path("data/tracks.json"))
    parser.add_argument("--pose", type=Path, help="Local raw COCO YOLO pose ONNX, 640 RGB")
    parser.add_argument("--model", type=Path, help="Optional 224 RGB [0,1] ONNX classifier in LABELS order")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    try:
        analyze(
            args.video,
            [args.boxes[:4], args.boxes[4:]],
            args.out,
            args.model,
            args.threshold,
            args.pose,
            args.max_frames,
        )
    except ValueError as e:
        parser.error(str(e))
