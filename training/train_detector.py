"""Fine-tuning YOLO11n (pre-antrenat COCO) pe screenshot-urile 2captcha → detector de widget, 8 clase.

    python -m training.train_detector                    # implicit: 60 epoci, auto (cuda/mps/cpu)
    python -m training.train_detector --epochs 30 --device cpu

Ieșire:
    runs/detect/widgets/            → tot ce produce Ultralytics (results.png, confusion_matrix.png, ...)
    runs/detect/widgets/learning_curves.png  → curbele noastre, pentru prezentare
    weights/detector.pt         → modelul folosit de perception/detector.py
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_curves(csv: Path, out: Path):
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, col in [("box", "box_loss"), ("cls", "cls_loss"), ("dfl", "dfl_loss")]:
        ax[0].plot(ep, df[f"train/{col}"], label=f"train {name}")
        ax[0].plot(ep, df[f"val/{col}"], "--", label=f"val {name}")
    ax[0].set(title="Loss", xlabel="epocă")
    ax[0].legend(fontsize=8)
    ax[1].plot(ep, df["metrics/mAP50(B)"], label="mAP@50")
    ax[1].plot(ep, df["metrics/mAP50-95(B)"], label="mAP@50-95")
    ax[1].set(title="mAP (validare)", xlabel="epocă", ylim=(0, 1.02))
    ax[1].legend()
    ax[2].plot(ep, df["metrics/precision(B)"], label="precision")
    ax[2].plot(ep, df["metrics/recall(B)"], label="recall")
    ax[2].set(title="Precision / Recall (validare)", xlabel="epocă", ylim=(0, 1.02))
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("YOLO11n – detector widget CAPTCHA (fine-tuning pe 2captcha demo)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def _resolve_device(device: str | None) -> str:
    """Resolve 'auto'/None to CUDA, MPS, or CPU."""
    if device and device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo_widgets/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="weights pre-antrenate COCO")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = _resolve_device(a.device)

    model = YOLO(a.model)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
        project="runs/detect", name="widgets", exist_ok=True,
        patience=20, seed=0,
        fliplr=0.0,  # screenshot-uri cu text: oglindirea nu apare în realitate
    )
    run = Path(model.trainer.save_dir)  # Ultralytics poate prefixa calea cu runs_dir-ul său
    plot_curves(run / "results.csv", run / "learning_curves.png")
    Path("weights").mkdir(exist_ok=True)
    shutil.copy(run / "weights/best.pt", "weights/detector.pt")
    print(f"\n✔ model: weights/detector.pt\n✔ curbe: {run / 'learning_curves.png'}")


if __name__ == "__main__":
    main()
