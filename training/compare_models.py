"""MobileNetV2 与 ResNet50 的可选基准对比训练。"""
from __future__ import annotations
import json
import tensorflow as tf
from training.dataset import create_datasets
from utils.config import IMAGE_SIZE, LOGS_DIR

def _model(backbone: str) -> tf.keras.Model:
    maker = tf.keras.applications.MobileNetV2 if backbone == "MobileNetV2" else tf.keras.applications.ResNet50
    base = maker(include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)); base.trainable = False
    inputs = tf.keras.Input((*IMAGE_SIZE, 3)); x = maker.preprocess_input(inputs); x = base(x, training=False)
    outputs = tf.keras.layers.Dense(5, activation="softmax")(tf.keras.layers.GlobalAveragePooling2D()(x))
    model = tf.keras.Model(inputs, outputs, name=backbone)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"]); return model

def compare(epochs: int = 5, batch_size: int = 32) -> dict[str, float]:
    """快速对比；正式训练建议仍使用 train.py 的两阶段策略。"""
    train, val, _ = create_datasets(batch_size); results = {}
    for name in ("MobileNetV2", "ResNet50"):
        history = _model(name).fit(train, validation_data=val, epochs=epochs, verbose=1)
        results[name] = float(max(history.history["val_accuracy"]))
    (LOGS_DIR / "reports" / "model_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

if __name__ == "__main__": print(compare())
