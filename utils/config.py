"""项目全局配置与日志初始化。"""
from __future__ import annotations

import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
DISPLAY_NAMES = ["Daisy", "Dandelion", "Rose", "Sunflower", "Tulip"]
IMAGE_SIZE = (224, 224)
SEED = 42


def setup_logger(name: str) -> logging.Logger:
    """创建同时写入控制台和 logs/system.log 的幂等日志器。"""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    for handler in (logging.StreamHandler(), logging.FileHandler(LOGS_DIR / "system.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
