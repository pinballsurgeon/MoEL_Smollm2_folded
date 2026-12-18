import argparse
import json
from pathlib import Path

import cv2


def render(source, trace, output):
    data = json.loads(trace.read_text(encoding="utf-8"))
    rows = data["rows"]
    video = cv2.VideoCapture(str(source))
    fps = video.get(cv2.CAP_PROP_FPS)
    size = tuple(int(video.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,
                                                cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        video.release()
        raise RuntimeError("Could not open video writer")
    frame = 0
    try:
        while True:
            ok, image = video.read()
            if not ok:
                break
            t = frame / fps
            cv2.rectangle(image, (0, 0), (720, 112), (244, 248, 250), -1)
            cv2.putText(image, "MoEL folded weight space", (36, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, (53, 43, 29), 2, cv2.LINE_AA)
            if t >= 16:
                row = rows[min(int((t-16) * len(rows)/13), len(rows)-1)]
                cv2.rectangle(image, (0, 877), (720, 1280), (244, 248, 250), -1)
                lines = [
                    ("GREEDY TEXT GENERATION", 920, .78),
                    ("Separate prompt replay", 955, .54),
                    (data["prompt"], 1010, .67),
                    ("Dense   " + " ".join(row["dense"].split())[-51:], 1070, .56),
                    ("Folded  " + " ".join(row["folded"].split())[-51:], 1122, .56),
                    (f'Step {row["step"]}   /   ' +
                     ("same input prefix" if row["same_prefix"] else "different input prefixes"),
                     1190, .56),
                ]
                for label, y, scale in lines:
                    cv2.putText(image, label, (36, y), cv2.FONT_HERSHEY_SIMPLEX,
                                scale, (53, 43, 29), 1, cv2.LINE_AA)
            writer.write(image)
            frame += 1
    finally:
        writer.release()
        video.release()
    if frame == 0:
        raise ValueError("Input contained no frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "trace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.source, args.trace, args.output)
