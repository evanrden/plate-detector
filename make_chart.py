"""Draw results/training.png from YOLOv5's results/results.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "results" / "results.csv")
df.columns = [c.strip() for c in df.columns]
epoch = df["epoch"] + 1

fig, (loss, metrics) = plt.subplots(1, 2, figsize=(11, 4))
for col, name in [("train/box_loss", "box (train)"), ("val/box_loss", "box (test)"),
                  ("train/obj_loss", "object (train)"), ("val/obj_loss", "object (test)")]:
    loss.plot(epoch, df[col], marker="o", ms=3, label=name)
loss.set(title="Loss (lower is better)", xlabel="epoch")
loss.legend()

for col, name in [("metrics/precision", "precision"), ("metrics/recall", "recall"),
                  ("metrics/mAP_0.5", "mAP@0.5"), ("metrics/mAP_0.5:0.95", "mAP@0.5:0.95")]:
    metrics.plot(epoch, df[col], marker="o", ms=3, label=name)
metrics.set(title="Test-set scores (see README: inflated by overlap)", xlabel="epoch", ylim=(0, 1))
metrics.legend(loc="lower right")

fig.tight_layout()
fig.savefig(ROOT / "results" / "training.png", dpi=110)
print("saved results/training.png")
