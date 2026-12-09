
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean

import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path("results/gan/full/validation")
SOURCE = OUTPUT / "per_image_metrics.csv"

MODELS = [
    "Bicubic",
    "Pretrained_RRDB",
    "Pilot_GAN",
    "GAN_Epoch_3"
]

LABELS = [
    "Bicubic",
    "Pretrained RRDB",
    "Pilot GAN",
    "Full GAN"
]

groups = defaultdict(list)

with SOURCE.open(newline="") as f:
    for row in csv.DictReader(f):

        if row["model"] in MODELS:
            groups[
                (row["class"], row["model"])
            ].append(
                (float(row["psnr"]),
                 float(row["ssim"]))
            )

classes = sorted({
    key[0] for key in groups
})

summary = []

for cls in classes:

    baseline = groups[(cls, "Bicubic")]

    base_psnr = mean(v[0] for v in baseline)
    base_ssim = mean(v[1] for v in baseline)

    for model in MODELS:

        values = groups[(cls, model)]

        psnr = mean(v[0] for v in values)
        ssim = mean(v[1] for v in values)

        summary.append({
            "class": cls,
            "model": model,
            "images": len(values),
            "psnr": psnr,
            "ssim": ssim,
            "psnr_gain": psnr - base_psnr,
            "ssim_gain": ssim - base_ssim
        })

with (OUTPUT / "classwise_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

lookup = {
    (r["class"], r["model"]): r
    for r in summary
}

x = np.arange(len(classes))
width = 0.20

for metric in ["psnr", "ssim"]:

    fig, ax = plt.subplots(figsize=(16, 7))

    for i, model in enumerate(MODELS):

        values = [
            lookup[(cls, model)][metric]
            for cls in classes
        ]

        ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=LABELS[i]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        classes, rotation=35, ha="right"
    )

    ax.set_ylabel(
        "PSNR (dB)" if metric == "psnr"
        else "SSIM"
    )

    ax.set_title(
        f"GeoEnhance AI - Class-wise {metric.upper()}"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"classwise_{metric}.png",
        dpi=300
    )

    plt.close(fig)

print("\nPILOT GAN VS BICUBIC")
print("-" * 65)

for cls in classes:

    row = lookup[(cls, "Pilot_GAN")]

    print(
        f"{cls:22s} | "
        f"PSNR gain: {row['psnr_gain']:+.4f} dB | "
        f"SSIM gain: {row['ssim_gain']:+.4f}"
    )

print("\nClass-wise analysis completed.")
print("Saved to:", OUTPUT)
