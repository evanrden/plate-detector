"""Draw a training chart from a YOLOv5 results.csv.

Usage:  python make_chart.py results            -> results/training.png
        python make_chart.py results/november-2024
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("folder", nargs="?", default="results",
                    help="folder with results.csv, relative to this script (default: results)")
args = parser.parse_args()
RUN = ROOT / args.folder
df = pd.read_csv(RUN / "results.csv")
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
metrics.set(title="Scores on the test photos", xlabel="epoch", ylim=(0, 1))
metrics.legend(loc="lower right")

fig.tight_layout()
fig.savefig(RUN / "training.png", dpi=110)
print(f"saved {(RUN / 'training.png').relative_to(ROOT)}")
