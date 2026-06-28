"""两阶段迁移学习训练入口，训练结束自动评估及导出模型。"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import tensorflow as tf
from training.dataset import create_datasets
from training.model import build_model, unfreeze_last_layers
from utils.config import DISPLAY_NAMES, IMAGE_SIZE, LOGS_DIR, MODELS_DIR, setup_logger
from utils.download_dataset import prepare_dataset
from utils.visualization import plot_training_curves

LOGGER = setup_logger(__name__)


def export_models(model: tf.keras.Model) -> None:
    """导出 TensorFlow SavedModel 与 ONNX；ONNX 可选依赖缺失时记录警告。"""
    saved = MODELS_DIR / "saved_model"
    if saved.exists(): import shutil; shutil.rmtree(saved)
    try: model.export(str(saved))
    except AttributeError: tf.saved_model.save(model, str(saved))
    try:
        import tf2onnx
        spec = (tf.TensorSpec((None, *IMAGE_SIZE, 3), tf.float32, name="image"),)
        tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=str(MODELS_DIR / "model.onnx"))
    except Exception as exc: LOGGER.warning("ONNX 导出失败（不影响 Keras/SavedModel 使用）：%s", exc)


def train(epochs: int = 30, batch_size: int = 32) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(42); prepare_dataset()
    MODELS_DIR.mkdir(exist_ok=True); (MODELS_DIR / "checkpoints").mkdir(exist_ok=True)
    train_ds, val_ds, _ = create_datasets(batch_size)
    model = build_model(); path = MODELS_DIR / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, mode="max", restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(path, monitor="val_accuracy", mode="max", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=.3),
        tf.keras.callbacks.TensorBoard(log_dir=str(LOGS_DIR / "tensorboard"), update_freq="epoch"),
        tf.keras.callbacks.CSVLogger(str(LOGS_DIR / "training.csv")),
    ]
    started = time.perf_counter(); head_epochs = max(1, epochs // 2)
    first = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=callbacks, verbose=1)
    unfreeze_last_layers(model)
    second = model.fit(train_ds, validation_data=val_ds, initial_epoch=len(first.history["loss"]), epochs=epochs, callbacks=callbacks, verbose=1)
    history = {key: first.history.get(key, []) + second.history.get(key, []) for key in set(first.history) | set(second.history)}
    plot_training_curves(history, LOGS_DIR / "curves")
    model = tf.keras.models.load_model(path)
    export_models(model)
    info = {"model_name": model.name, "input_size": [*IMAGE_SIZE, 3], "class_count": 5,
            "classes": DISPLAY_NAMES, "parameter_count": int(model.count_params()),
            "validation_accuracy": float(max(history.get("val_accuracy", [0]))),
            "training_seconds": round(time.perf_counter() - started, 2), "tensorflow_version": tf.__version__}
    (MODELS_DIR / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    from training.evaluate import evaluate
    evaluate(batch_size); return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--epochs", type=int, default=30); parser.add_argument("--batch-size", type=int, default=32)
    arguments = parser.parse_args(); train(arguments.epochs, arguments.batch_size)
