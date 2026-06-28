"""高吞吐 TensorFlow 数据流水线。"""
from __future__ import annotations

from typing import Tuple
import tensorflow as tf

from utils.config import CLASS_NAMES, DATA_DIR, IMAGE_SIZE, SEED


def create_datasets(batch_size: int = 32) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """创建带 cache/shuffle/batch/prefetch 的训练、验证和测试集。"""
    common = dict(labels="inferred", label_mode="int", image_size=IMAGE_SIZE,
                  batch_size=batch_size, seed=SEED, class_names=CLASS_NAMES)
    train = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", shuffle=True, **common)
    val = tf.keras.utils.image_dataset_from_directory(DATA_DIR / "val", shuffle=False, **common)
    test = tf.keras.utils.image_dataset_from_directory(DATA_DIR / "test", shuffle=False, **common)
    autotune = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000, seed=SEED, reshuffle_each_iteration=True).prefetch(autotune)
    val = val.cache().prefetch(autotune)
    test = test.cache().prefetch(autotune)
    return train, val, test
