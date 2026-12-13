"""Live webcam demo.

    python -m tsr.webcam --model models/tsr.keras

Note: this is a *classifier*, not a detector. It classifies the square region
in the centre of the frame (drawn as a box), so hold the sign inside the box.
Press q to quit.
"""

from __future__ import annotations

import argparse

import cv2
import keras
import numpy as np

from tsr.data import class_names_for, is_color_model, preprocess_image

FONT = cv2.FONT_HERSHEY_SIMPLEX
RED = (0, 0, 255)


def center_box(frame: np.ndarray, frac: float = 0.5) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    side = int(min(h, w) * frac)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return x0, y0, x0 + side, y0 + side


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/tsr.keras")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.75, help="minimum probability to show a label")
    a = p.parse_args()

    model = keras.models.load_model(a.model)
    names, color = class_names_for(model), is_color_model(model)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {a.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            x0, y0, x1, y1 = center_box(frame)
            roi_rgb = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)  # OpenCV frames are BGR
            probs = model.predict(preprocess_image(roi_rgb, color)[np.newaxis], verbose=0)[0]
            cls, prob = int(probs.argmax()), float(probs.max())

            cv2.rectangle(frame, (x0, y0), (x1, y1), RED, 2)
            label = f"{cls} {names[cls]}" if prob >= a.threshold else "-"
            cv2.putText(frame, f"CLASS: {label}", (20, 35), FONT, 0.75, RED, 2, cv2.LINE_AA)
            cv2.putText(frame, f"PROBABILITY: {prob:.1%}", (20, 75), FONT, 0.75, RED, 2, cv2.LINE_AA)
            cv2.imshow("Traffic sign recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
