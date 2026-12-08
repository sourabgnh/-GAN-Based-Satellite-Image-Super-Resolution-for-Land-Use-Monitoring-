
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


OUTPUT = Path("results/validation_multiclass")
INPUT = OUTPUT / "per_image_metrics.csv"

MODELS = [
    "Bicubic",
    "Pretrained_500",
    "Epoch_10"
]

groups = defaultdict(list)

with open(INPUT, newline="") as file:

    for row in csv.DictReader(file):

        if row["model"] in MODELS:

            groups[
                (row["class"], row["model"])
            ].append((
                float(row["psnr"]),
                float(row["ssim"])
            ))

classes = sorted({
    key[0] for key in groups
})

results = []

print("\n===== CLASS-WISE RESULTS =====")

for class_name in classes:

    row = {"class": class_name}

    for model in MODELS:

        values = np.array(
            groups[(class_name, model)]
        )

        row[f"{model}_psnr"] = float(
            values[:, 0].mean()
        )

        row[f"{model}_ssim"] = float(
            values[:, 1].mean()
        )

    row["psnr_gain"] = (
        row["Epoch_10_psnr"]
        - row["Bicubic_psnr"]
    )

    row["ssim_gain"] = (
        row["Epoch_10_ssim"]
        - row["Bicubic_ssim"]
    )

    results.append(row)

    print(
        f"{class_name:24s} | "
        f"PSNR gain: {row['psnr_gain']:+.4f} dB | "
        f"SSIM gain: {row['ssim_gain']:+.4f}"
    )


with open(
    OUTPUT / "classwise_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# Generate comparison graphs

x = np.arange(len(classes))
width = 0.25

for metric in ["psnr", "ssim"]:

    plt.figure(figsize=(14, 7))

    for index, model in enumerate(MODELS):

        values = [
            row[f"{model}_{metric}"]
            for row in results
        ]

        plt.bar(
            x + (index - 1) * width,
            values,
            width,
            label=model
        )

    plt.xticks(
        x,
        classes,
        rotation=35,
        ha="right"
    )

    plt.ylabel(
        "PSNR (dB)" if metric == "psnr"
        else "SSIM"
    )

    plt.title(
        f"Class-wise {metric.upper()} Comparison"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"classwise_{metric}.png",
        dpi=300
    )

    plt.close()


print("\nAnalysis completed.")
print("Results saved to:", OUTPUT)
