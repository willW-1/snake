"""画训练曲线：只读数字，只写图片。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training(
    scores: list[int],
    rewards: list[float],
    losses: list[float | None],
    eps: list[float],
    out_path: str | Path,
    window: int = 20,
) -> None:
    """把一局一个点的序列画成 3 张子图并存到 out_path。"""
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(12, 3.5))
    x = list(range(len(scores)))
    ax0.plot(x, scores, label="Raw", alpha=0.4)
    if len(scores) >= window:
        x = list(range(window - 1, len(scores)))
        ma = np.convolve(scores, np.ones(window) / window, mode="valid")
        ax0.plot(x, ma, label="Exponential moving average")
    ax0.set_title("Score")
    ax0.set_xlabel("Episode")
    ax0.legend()
    pairs = [(i, l) for i, l in enumerate(losses) if l is not None]
    ax1.plot([i for i, _ in pairs], [l for _, l in pairs])
    ax1.set_title("Loss")
    ax1.set_xlabel("Episode")
    x = list(range(len(eps)))
    ax2.plot(x, eps)
    ax2.set_title("Epsilon")
    ax2.set_xlabel("Episode")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig=fig)

if __name__ == "__main__":
    scores = list(range(20))
    out_path = "runs/_test_probe.png"
    plot_training(scores=scores, rewards=scores, losses=scores, eps=scores, out_path=out_path, window=5)
