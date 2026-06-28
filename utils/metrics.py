"""评估指标、报告和图表生成。"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize


def save_evaluation_artifacts(y_true: np.ndarray, probabilities: np.ndarray, labels: list[str], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    (output_dir / "classification_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6)); sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(output_dir / "confusion_matrix.png", dpi=160); plt.close()
    y_bin = label_binarize(y_true, classes=range(len(labels)))
    plt.figure(figsize=(7, 6))
    for index, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_bin[:, index], probabilities[:, index])
        plt.plot(fpr, tpr, label=f"{label} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=160); plt.close()
    return report
