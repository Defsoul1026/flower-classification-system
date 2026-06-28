"""OpenCV 摄像头实时识别。"""
from __future__ import annotations
import time
import cv2
from inference.predict import FlowerPredictor


def main() -> None:
    predictor, camera = FlowerPredictor(), cv2.VideoCapture(0)
    if not camera.isOpened(): raise RuntimeError("无法打开摄像头")
    previous = time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok: break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = predictor.predict_array(cv2.resize(rgb, (224, 224)).astype("float32"))
            now = time.perf_counter(); fps = 1 / max(now - previous, 1e-6); previous = now
            text = f"{result['prediction']} {result['confidence']:.1%} | FPS {fps:.1f}"
            cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 0), 2)
            cv2.imshow("Flower Recognition (ESC to exit)", frame)
            if cv2.waitKey(1) == 27: break
    finally: camera.release(); cv2.destroyAllWindows()

if __name__ == "__main__": main()
