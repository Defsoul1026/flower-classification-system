"""训练历史与预测结果可视化。"""
from __future__ import annotations
from pathlib import Path
from typing import Mapping, Sequence
import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: Mapping[str, Sequence[float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        plt.figure(figsize=(7, 4))
        plt.plot(history.get(metric, []), label="train")
        plt.plot(history.get(f"val_{metric}", []), label="validation")
        plt.title(title); plt.xlabel("Epoch"); plt.ylabel(metric); plt.legend(); plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png", dpi=160); plt.close()


def probability_chart(scores: np.ndarray, labels: Sequence[str]):
    """返回 Streamlit/Matplotlib 可展示的概率图。"""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(labels, scores, color="#7C3AED")
    ax.set_xlim(0, 1); ax.set_xlabel("Probability")
    for index, score in enumerate(scores): ax.text(float(score) + .01, index, f"{score:.1%}")
    fig.tight_layout()
    return fig
