"""加载最佳模型并输出完整测试集评估报告。"""
from __future__ import annotations
import json
import numpy as np
import tensorflow as tf
from training.dataset import create_datasets
from utils.config import DISPLAY_NAMES, LOGS_DIR, MODELS_DIR, setup_logger
from utils.metrics import save_evaluation_artifacts

LOGGER = setup_logger(__name__)


def evaluate(batch_size: int = 32) -> dict:
    model_path = MODELS_DIR / "best_model.keras"
    if not model_path.exists(): raise FileNotFoundError("未找到模型，请先训练")
    _, _, test = create_datasets(batch_size)
    model = tf.keras.models.load_model(model_path, compile=False)
    probabilities = model.predict(test, verbose=1)
    y_true = np.concatenate([labels.numpy() for _, labels in test])
    report = save_evaluation_artifacts(y_true, probabilities, DISPLAY_NAMES, LOGS_DIR / "reports")
    accuracy = float((probabilities.argmax(axis=1) == y_true).mean())
    result = {"test_accuracy": accuracy, "report": report}
    (LOGS_DIR / "reports" / "evaluation_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("测试准确率：%.4f", accuracy)
    return result


if __name__ == "__main__": print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
