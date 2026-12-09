
import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt

from scripts.validate_checkpoints import (
    DEVICE,
    get_validation_files,
    evaluate,
    save_csv
)


# Configuration
OUTPUT = Path("results/gan/full/validation")
CHECKPOINT_DIR = Path("weights/gan/full")
BEST_CHECKPOINT = CHECKPOINT_DIR / "generator_best.pth"

PHASE1_CHECKPOINT = Path(
    "weights/multiclass/generator_best.pth"
)

PILOT_CHECKPOINT = Path(
    "weights/gan/pilot/generator_epoch_1.pth"
)


def generate_graphs(results):

    epochs = results[3:]
    epoch_numbers = list(range(1, 6))

    for metric, ylabel in [
        ("psnr", "PSNR (dB)"),
        ("ssim", "SSIM")
    ]:

        plt.figure(figsize=(10, 6))

        plt.plot(
            epoch_numbers,
            [r[metric] for r in epochs],
            marker="o",
            label="Full GAN"
        )

        for baseline in results[:3]:

            plt.axhline(
                baseline[metric],
                linestyle="--",
                label=baseline["model"]
            )

        plt.xlabel("GAN Epoch")
        plt.ylabel(ylabel)
        plt.title(f"GAN Validation {ylabel}")
        plt.xticks(epoch_numbers)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"validation_{metric}.png",
            dpi=300
        )

        plt.close()

    # Training loss graphs
    log_path = Path(
        "results/gan/full/training_log.csv"
    )

    with open(log_path, newline="") as file:
        logs = list(csv.DictReader(file))

    x = [int(r["epoch"]) for r in logs]

    for metric in [
        "generator_loss",
        "pixel_loss",
        "adversarial_loss",
        "discriminator_loss"
    ]:

        plt.figure(figsize=(10, 6))

        plt.plot(
            x,
            [float(r[metric]) for r in logs],
            marker="o"
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(metric.replace("_", " ").title())
        plt.xticks(x)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"{metric}.png",
            dpi=300
        )

        plt.close()

    # Discriminator probability graph
    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        [float(r["d_real_probability"]) for r in logs],
        marker="o",
        label="Real images"
    )

    plt.plot(
        x,
        [float(r["d_fake_probability"]) for r in logs],
        marker="s",
        label="Generated images"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Probability")
    plt.title("Discriminator Predictions")
    plt.xticks(x)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "discriminator_probabilities.png",
        dpi=300
    )

    plt.close()


def main():

    print("Device:", DEVICE)

    if BEST_CHECKPOINT.exists():
        raise FileExistsError(
            "Best GAN checkpoint already exists."
        )

    if (OUTPUT / "validation_summary.csv").exists():
        raise FileExistsError(
            "GAN validation results already exist."
        )

    models = [
        ("Bicubic", None),
        ("Pretrained_RRDB", PHASE1_CHECKPOINT),
        ("Pilot_GAN", PILOT_CHECKPOINT)
    ]

    for epoch in range(1, 6):

        models.append((
            f"GAN_Epoch_{epoch}",
            CHECKPOINT_DIR /
            f"generator_epoch_{epoch}.pth"
        ))

    # Verify checkpoints before evaluation
    for name, checkpoint in models:

        if checkpoint is not None:
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    files = get_validation_files()

    results = []
    all_records = []

    for name, checkpoint in models:

        result, records = evaluate(
            name,
            files,
            checkpoint
        )

        results.append(result)
        all_records.extend(records)

    # Best full GAN checkpoint
    best = max(
        results[3:],
        key=lambda r: (r["psnr"], r["ssim"])
    )

    best_ssim = max(
        results[3:],
        key=lambda r: r["ssim"]
    )

    best_epoch = int(
        best["model"].split("_")[-1]
    )

    shutil.copyfile(
        CHECKPOINT_DIR /
        f"generator_epoch_{best_epoch}.pth",
        BEST_CHECKPOINT
    )

    save_csv(
        OUTPUT / "validation_summary.csv",
        results
    )

    save_csv(
        OUTPUT / "per_image_metrics.csv",
        all_records
    )

    generate_graphs(results)

    print("\n===== VALIDATION SUMMARY =====")

    for r in results:

        print(
            f"{r['model']:20s} | "
            f"PSNR: {r['psnr']:.4f} | "
            f"SSIM: {r['ssim']:.4f}"
        )

    print("\n===== BEST FULL GAN =====")
    print("Model:", best["model"])
    print(f"PSNR: {best['psnr']:.4f} dB")
    print(f"SSIM: {best['ssim']:.4f}")

    print("\nBest full GAN SSIM model:",
          best_ssim["model"])

    print("\n===== IMPROVEMENTS =====")

    for baseline in results[:3]:

        print(f"\nCompared with {baseline['model']}:")

        print(
            f"PSNR difference: "
            f"{best['psnr'] - baseline['psnr']:+.4f} dB"
        )

        print(
            f"SSIM difference: "
            f"{best['ssim'] - baseline['ssim']:+.4f}"
        )

    overall_best = max(
        results,
        key=lambda r: (r["psnr"], r["ssim"])
    )

    print("\n===== OVERALL BEST MODEL =====")
    print("Model:", overall_best["model"])
    print(f"PSNR: {overall_best['psnr']:.4f} dB")
    print(f"SSIM: {overall_best['ssim']:.4f}")

    print("\nBest GAN weights:", BEST_CHECKPOINT)
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
