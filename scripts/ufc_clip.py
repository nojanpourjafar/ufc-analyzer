"""Isolated, zero-shot CLIP evaluation against manually labeled local frames."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ufc_vision import LABELS


def normalized(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError("degenerate embeddings")
    return v / length


def report(truth, pred):
    if not truth or len(truth) != len(pred):
        raise ValueError("missing predictions or labels")
    counts = Counter(truth)
    correct = Counter(t for t, p in zip(truth, pred) if t == p)
    recall = {key: correct[key] / n for key, n in counts.items()}
    return {
        "frames": len(truth),
        "accuracy": sum(correct.values()) / len(truth),
        "macro_recall": float(np.mean(list(recall.values()))),
        "support": dict(counts),
        "recall": recall,
    }


def embeddings(session, values, name):
    feeds = {k.name: values[k.name] for k in session.get_inputs()}
    return session.run([name], feeds)[0]


def evaluate(folder, video, annotations):
    import cv2
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

    def session(name):
        return InferenceSession(
            str(folder / "onnx" / f"{name}_model_quantized.onnx"), providers=["CPUExecutionProvider"]
        )

    text, vision = session("text"), session("vision")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_padding(length=77, pad_id=49407, pad_token="<|endoftext|>")
    tokenizer.enable_truncation(max_length=77)
    classes = LABELS[:-1]
    tokens = tokenizer.encode_batch(
        [f"a photograph of two athletes in an MMA fight showing {label}" for label in classes]
    )
    vectors = normalized(
        embeddings(
            text,
            {
                "input_ids": np.array([t.ids for t in tokens], np.int64),
                "attention_mask": np.array([t.attention_mask for t in tokens], np.int64),
            },
            "text_embeds",
        )
    )
    labels = {}
    for r in json.loads(annotations.read_text()):
        if r["video"] != video.name or r["label"] not in classes:
            continue
        if r["frame"] in labels:
            raise ValueError("use one reviewed class per frame")
        labels[r["frame"]] = r
    cap = cv2.VideoCapture(str(video))
    truth, pred = [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        for index, row in sorted(labels.items()):
            if abs(fps - row["fps"]) > 0.02 or index < 0:
                raise ValueError("invalid frame or mismatched frame rate")
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("frame unavailable")
            h, w = frame.shape[:2]
            ratio = 224 / min(w, h)
            frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_CUBIC)
            y, x = [(s - 224) // 2 for s in frame.shape[:2]]
            rgb = frame[y : y + 224, x : x + 224, ::-1] / 255
            pixels = (rgb - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
            v = normalized(
                embeddings(
                    vision,
                    {"pixel_values": pixels.transpose(2, 0, 1)[None].astype("float32")},
                    "image_embeds",
                )
            )
            truth.append(row["label"])
            pred.append(classes[int((v @ vectors.T).argmax())])
    finally:
        cap.release()
    return report(truth, pred)


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "video", "annotations"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with cli_errors():
        for path in (args.folder, args.video, args.annotations):
            if not path.exists():
                raise SystemExit(f"Missing input: {path}")
        print(json.dumps(evaluate(args.folder, args.video, args.annotations), indent=2))
