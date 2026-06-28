"""单图、批量及 ONNX Runtime 花卉识别。"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from utils.config import DISPLAY_NAMES, IMAGE_SIZE, LOGS_DIR, MODELS_DIR, setup_logger
from utils.visualization import probability_chart

LOGGER = setup_logger(__name__)


class FlowerPredictor:
    """线程安全的 Keras 推理封装。"""
    def __init__(self, model_path: Path = MODELS_DIR / "best_model.keras") -> None:
        if not model_path.exists(): raise FileNotFoundError(f"模型不存在：{model_path}，请先执行 python -m training.train")
        self.model = tf.keras.models.load_model(model_path, compile=False)

    @staticmethod
    def load_image(source: str | Path | bytes) -> np.ndarray:
        if isinstance(source, bytes):
            image = Image.open(__import__("io").BytesIO(source)).convert("RGB")
        else: image = Image.open(source).convert("RGB")
        return np.asarray(image.resize(IMAGE_SIZE), dtype=np.float32)

    def predict_array(self, image: np.ndarray) -> dict[str, Any]:
        scores = self.model.predict(image[None, ...], verbose=0)[0]
        order = np.argsort(scores)[::-1]
        result = {"prediction": DISPLAY_NAMES[int(order[0])], "confidence": float(scores[order[0]]),
                  "top3": [{"class": DISPLAY_NAMES[int(i)], "score": float(scores[i])} for i in order[:3]],
                  "probabilities": scores.tolist()}
        return result

    def predict(self, source: str | Path | bytes) -> dict[str, Any]: return self.predict_array(self.load_image(source))


class ONNXFlowerPredictor(FlowerPredictor):
    """使用 ONNX Runtime 的部署推理实现，输出结构与 Keras 版本一致。"""
    def __init__(self, model_path: Path = MODELS_DIR / "model.onnx") -> None:
        if not model_path.exists(): raise FileNotFoundError(f"ONNX 模型不存在：{model_path}")
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_array(self, image: np.ndarray) -> dict[str, Any]:
        scores = self.session.run(None, {self.input_name: image[None, ...].astype(np.float32)})[0][0]
        order = np.argsort(scores)[::-1]
        return {"prediction": DISPLAY_NAMES[int(order[0])], "confidence": float(scores[order[0]]),
                "top3": [{"class": DISPLAY_NAMES[int(i)], "score": float(scores[i])} for i in order[:3]],
                "probabilities": scores.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description="花卉图片识别")
    parser.add_argument("image", type=Path); parser.add_argument("--save-chart", action="store_true")
    parser.add_argument("--batch", action="store_true", help="将 image 作为目录，批量预测其图片")
    parser.add_argument("--onnx", action="store_true", help="使用 ONNX Runtime 进行推理")
    args = parser.parse_args(); predictor = ONNXFlowerPredictor() if args.onnx else FlowerPredictor()
    if args.batch:
        suffixes = {".jpg", ".jpeg", ".png"}
        files = sorted(path for path in args.image.rglob("*") if path.suffix.lower() in suffixes)
        if not files: raise FileNotFoundError("目录中没有可识别图片")
        for path in files:
            item = predictor.predict(path); print(f"{path.name}\t{item['prediction']}\t{item['confidence']:.2%}")
        return
    result = predictor.predict(args.image)
    print(f"Prediction:\n{result['prediction']}\n\nConfidence:\n{result['confidence']:.2%}\n\nTop3:")
    for item in result["top3"]: print(f"{item['class']} {item['score']:.2%}")
    if args.save_chart:
        fig = probability_chart(np.array(result["probabilities"]), DISPLAY_NAMES)
        path = LOGS_DIR / "prediction_probabilities.png"; fig.savefig(path, dpi=160); print(f"概率图已保存：{path}")

if __name__ == "__main__": main()
