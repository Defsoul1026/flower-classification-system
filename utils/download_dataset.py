"""下载、校验并可复现地划分 TensorFlow 官方花卉数据集。"""
from __future__ import annotations

import json
import shutil
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from utils.config import CLASS_NAMES, DATA_DIR, LOGS_DIR, SEED, setup_logger

URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LOGGER = setup_logger(__name__)


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def _download_and_extract() -> Path:
    """仅当原始目录不存在时下载并安全解压数据集。"""
    raw = DATA_DIR / "raw" / "flower_photos"
    if raw.exists() and all((raw / name).exists() for name in CLASS_NAMES):
        return raw
    archive = DATA_DIR / "raw" / "flower_photos.tgz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        LOGGER.info("正在下载官方数据集：%s", URL)
        urllib.request.urlretrieve(URL, archive)
    LOGGER.info("正在解压数据集")
    with tarfile.open(archive, "r:gz") as tar:
        root = (DATA_DIR / "raw").resolve()
        for member in tar.getmembers():
            target = (root / member.name).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError("检测到不安全的压缩包路径")
        tar.extractall(root, filter="data")
    return raw


def _write_distribution(counts: Dict[str, Dict[str, int]]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    labels = CLASS_NAMES
    totals = [sum(counts[split][label] for split in counts) for label in labels]
    plt.figure(figsize=(9, 5))
    plt.bar(labels, totals, color="#5B8FF9")
    plt.title("Flower Dataset Class Distribution")
    plt.ylabel("Image count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(LOGS_DIR / "dataset_distribution.png", dpi=160)
    plt.close()
    (LOGS_DIR / "reports").mkdir(exist_ok=True)
    with open(LOGS_DIR / "reports" / "dataset_statistics.json", "w", encoding="utf-8") as f:
        json.dump(counts, f, ensure_ascii=False, indent=2)


def prepare_dataset(force: bool = False) -> Dict[str, Dict[str, int]]:
    """下载后按 80/10/10 写入 data/train、val、test，返回分布。"""
    raw = _download_and_extract()
    marker = DATA_DIR / ".split_complete.json"
    if not marker.exists() or force:
        for split in ("train", "val", "test"):
            target = DATA_DIR / split
            if target.exists():
                shutil.rmtree(target)
        rng = np.random.default_rng(SEED)
        for class_name in CLASS_NAMES:
            files = _images(raw / class_name)
            if not files:
                raise RuntimeError(f"类别 {class_name} 未找到有效图片")
            indices = rng.permutation(len(files))
            train_end, val_end = int(len(files) * 0.8), int(len(files) * 0.9)
            allocation = {
                "train": indices[:train_end], "val": indices[train_end:val_end], "test": indices[val_end:],
            }
            for split, selected in allocation.items():
                destination = DATA_DIR / split / class_name
                destination.mkdir(parents=True, exist_ok=True)
                for idx in selected:
                    source = files[int(idx)]
                    shutil.copy2(source, destination / source.name)
        marker.write_text(json.dumps({"seed": SEED}), encoding="utf-8")
    counts = {split: {name: len(_images(DATA_DIR / split / name)) for name in CLASS_NAMES}
              for split in ("train", "val", "test")}
    if any(value == 0 for split in counts.values() for value in split.values()):
        raise RuntimeError("数据集划分不完整，请使用 --force 重新构建")
    _write_distribution(counts)
    LOGGER.info("数据集统计：%s", counts)
    return counts


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="重新划分数据集")
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.force), ensure_ascii=False, indent=2))
