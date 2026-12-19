#!/usr/bin/env python3
"""Draw the confusion-matrix figures used in the slides.

Reads testing/confusion_matrices.json, which score_accuracy.py --confusion writes, and
saves presentation/assets/int8_{mlp,lenet,bert}_confusion.png. Needs matplotlib.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLOTHES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
FIGURES = {
    "mlp": ("MLP on FashionMNIST (10,000 test images)", CLOTHES, (21, 6.6), 8),
    "lenet": ("LeNet-5 on MNIST (10,000 test images)", [str(d) for d in range(10)], (21, 6.6), 8),
    "bert": ("BERT on SST-2 dev (872 sentences)", ["negative", "positive"], (15, 5), 16),
}

matrices = json.loads((REPO / "testing/confusion_matrices.json").read_text())
for name, (title, classes, size, font) in FIGURES.items():
    data = [np.array(matrices[name][key]) for key in ("fp32", "int8", "fp32_vs_int8")]
    scores = [m.trace() / m.sum() for m in data[:2]]
    differ = data[2].sum() - data[2].trace()
    panels = [(data[0], "Blues", f"FP32: {scores[0]:.2%}", "True class", "Predicted class"),
              (data[1], "Oranges", f"INT8: {scores[1]:.2%}", "True class", "Predicted class"),
              (data[2], "Greens", f"FP32 vs INT8: {differ} differ", "FP32 predicted class", "INT8 predicted class")]
    fig, axes = plt.subplots(1, 3, figsize=size)
    fig.suptitle(title, fontsize=15)
    for ax, (matrix, colours, heading, ylabel, xlabel) in zip(axes, panels):
        image = ax.imshow(matrix, cmap=colours)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.05)
        ax.set_title(heading, fontsize=13)
        ax.set_xticks(range(len(classes)), classes, rotation=45 if name == "mlp" else 0,
                      ha="right" if name == "mlp" else "center")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for (row, col), value in np.ndenumerate(matrix):
            dark = value > (matrix.min() + matrix.max()) / 2
            ax.text(col, row, value, ha="center", va="center", fontsize=font,
                    color="white" if dark else "0.2" if value else "0.7")
    fig.tight_layout()
    fig.savefig(REPO / f"presentation/assets/int8_{name}_confusion.png", dpi=150)
    plt.close(fig)
    print(name, *(heading for _, _, heading, _, _ in panels), sep=" | ")
