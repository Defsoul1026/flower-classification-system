"""迁移学习模型定义。"""
from __future__ import annotations

import tensorflow as tf
from utils.config import IMAGE_SIZE


def build_model(num_classes: int = 5) -> tf.keras.Model:
    """构建 MobileNetV2 + 数据增强分类模型。"""
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom(0.15), tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
    ], name="augmentation")
    base = tf.keras.applications.MobileNetV2(input_shape=(*IMAGE_SIZE, 3), include_top=False,
                                               weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_flower_classifier")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    return model


def unfreeze_last_layers(model: tf.keras.Model, count: int = 20) -> None:
    """解冻 MobileNetV2 末尾若干层，并重新编译微调模型。"""
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name)
    base.trainable = True
    for layer in base.layers[:-count]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
