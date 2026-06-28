"""Grad-CAM 解释性热力图生成。"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf


def make_gradcam(model: tf.keras.Model, image: np.ndarray, output_path: Path | None = None) -> np.ndarray:
    """对单张 0~255 图像生成 BGR/RGB 均可保存的 Grad-CAM 叠加图。"""
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name)
    conv_layer = next(layer for layer in reversed(base.layers) if isinstance(layer, tf.keras.layers.Conv2D))
    feature_model = tf.keras.Model(base.input, [conv_layer.output, base.output])
    with tf.GradientTape() as tape:
        inputs = tf.cast(image[None, ...], tf.float32)
        augmented = model.get_layer("augmentation")(inputs, training=False)
        preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(augmented)
        conv_output, features = feature_model(preprocessed, training=False)
        x = model.get_layer("gap")(features)
        x = model.layers[-3](x, training=False)
        x = model.layers[-2](x, training=False)
        predictions = model.get_layer("predictions")(x)
        class_id = tf.argmax(predictions[0])
        loss = predictions[:, class_id]
    gradients = tape.gradient(loss, conv_output)[0]
    weights = tf.reduce_mean(gradients, axis=(0, 1))
    heatmap = tf.maximum(tf.reduce_sum(conv_output[0] * weights, axis=-1), 0).numpy()
    heatmap /= heatmap.max() + 1e-8
    original = np.clip(image, 0, 255).astype(np.uint8)
    heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.cvtColor(original, cv2.COLOR_RGB2BGR), 0.62, colored, 0.38, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return overlay
