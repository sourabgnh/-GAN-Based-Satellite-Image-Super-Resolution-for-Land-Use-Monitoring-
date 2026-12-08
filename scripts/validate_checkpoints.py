
import csv
import time
import shutil
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
import torchvision.transforms.functional as TF

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

from models.esrgan.rrdbnet import RRDBNet


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET = Path("dataset/validation")
OUTPUT = Path("results/validation_multiclass")

OLD_CHECKPOINT = Path(
    "weights/generator_pretrained_500.pth"
)

CHECKPOINT_DIR = Path("weights/multiclass")

BEST_CHECKPOINT = CHECKPOINT_DIR / "generator_best.pth"

OUTPUT.mkdir(parents=True, exist_ok=True)


def to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy() * 255
    ).round().astype(np.uint8)


def calculate_metrics(hr, predicted):

    psnr = peak_signal_noise_ratio(
        hr,
        predicted,
        data_range=255
    )

    ssim = structural_similarity(
        hr,
        predicted,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim


def get_validation_files():

    files = []

    for class_dir in sorted(DATASET.iterdir()):

        if not class_dir.is_dir():
            continue

        class_files = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in
            (".jpg", ".jpeg", ".png")
        )

        print(
            f"{class_dir.name}: "
            f"{len(class_files)} images"
        )

        files.extend(class_files)

    if len(files) != 2700:
        raise ValueError(
            f"Expected 2700 images, found {len(files)}"
        )

    return files


def evaluate(name, files, checkpoint=None):

    print(f"\n===== Evaluating {name} =====")

    model = None

    if checkpoint is not None:

        model = RRDBNet().to(DEVICE)

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location=DEVICE,
                weights_only=True
            )
        )

        model.eval()

    psnr_values = []
    ssim_values = []
    records = []

    start = time.perf_counter()

    with torch.inference_mode():

        for index, path in enumerate(files, start=1):

            with Image.open(path) as img:
                hr = TF.to_tensor(
                    img.convert("RGB")
                )

            lr = TF.resize(
                hr,
                [
                    hr.shape[1] // 4,
                    hr.shape[2] // 4
                ],
                interpolation=TF.InterpolationMode.BICUBIC,
                antialias=True
            )

            if model is None:

                predicted = TF.resize(
                    lr,
                    list(hr.shape[1:]),
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True
                )

            else:

                predicted = model(
                    lr.unsqueeze(0).to(DEVICE)
                ).squeeze(0)

            hr_np = to_numpy(hr)
            predicted_np = to_numpy(predicted)

            psnr, ssim = calculate_metrics(
                hr_np,
                predicted_np
            )

            psnr_values.append(psnr)
            ssim_values.append(ssim)

            records.append({
                "model": name,
                "class": path.parent.name,
                "image": path.name,
                "psnr": psnr,
                "ssim": ssim
            })

            if index % 500 == 0:

                print(
                    f"Processed {index}/{len(files)}"
                )

    elapsed = time.perf_counter() - start

    result = {
        "model": name,
        "images": len(files),
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "time_seconds": elapsed
    }

    print(f"PSNR: {result['psnr']:.4f} dB")
    print(f"SSIM: {result['ssim']:.4f}")
    print(f"Time: {elapsed:.2f} seconds")

    del model

    return result, records


def save_csv(path, records):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)


def generate_graphs(results):

    epochs = results[2:]

    epoch_numbers = list(
        range(1, len(epochs) + 1)
    )

    # PSNR graph
    plt.figure(figsize=(10, 6))

    plt.plot(
        epoch_numbers,
        [r["psnr"] for r in epochs],
        marker="o",
        label="Multiclass generator"
    )

    plt.axhline(
        results[0]["psnr"],
        linestyle="--",
        label="Bicubic"
    )

    plt.axhline(
        results[1]["psnr"],
        linestyle=":",
        label="Previous generator"
    )

    plt.xlabel("Epoch")
    plt.ylabel("PSNR (dB)")
    plt.title("Validation PSNR Comparison")
    plt.xticks(epoch_numbers)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "validation_psnr.png",
        dpi=300
    )

    plt.close()

    # SSIM graph
    plt.figure(figsize=(10, 6))

    plt.plot(
        epoch_numbers,
        [r["ssim"] for r in epochs],
        marker="o",
        label="Multiclass generator"
    )

    plt.axhline(
        results[0]["ssim"],
        linestyle="--",
        label="Bicubic"
    )

    plt.axhline(
        results[1]["ssim"],
        linestyle=":",
        label="Previous generator"
    )

    plt.xlabel("Epoch")
    plt.ylabel("SSIM")
    plt.title("Validation SSIM Comparison")
    plt.xticks(epoch_numbers)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "validation_ssim.png",
        dpi=300
    )

    plt.close()

    # Training loss graph
    loss_path = Path(
        "results/multiclass/training_loss.csv"
    )

    with open(loss_path, newline="") as file:
        loss_data = list(csv.DictReader(file))

    plt.figure(figsize=(10, 6))

    plt.plot(
        [int(r["epoch"]) for r in loss_data],
        [
            float(r["average_l1_loss"])
            for r in loss_data
        ],
        marker="o"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Average L1 Loss")
    plt.title("Multiclass Generator Training Loss")
    plt.xticks(epoch_numbers)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "training_loss.png",
        dpi=300
    )

    plt.close()


def main():

    print("Device:", DEVICE)

    if BEST_CHECKPOINT.exists():
        raise FileExistsError(
            "Best checkpoint already exists."
        )

    if (OUTPUT / "validation_summary.csv").exists():
        raise FileExistsError(
            "Previous validation results exist."
        )

    print("\nValidation dataset:")

    files = get_validation_files()

    print("\nTotal validation images:", len(files))

    results = []
    all_records = []

    # Bicubic baseline
    result, records = evaluate(
        "Bicubic",
        files
    )

    results.append(result)
    all_records.extend(records)

    # Previous generator
    result, records = evaluate(
        "Pretrained_500",
        files,
        OLD_CHECKPOINT
    )

    results.append(result)
    all_records.extend(records)

    # Evaluate all ten epoch checkpoints
    for epoch in range(1, 11):

        checkpoint = CHECKPOINT_DIR / (
            f"generator_epoch_{epoch}.pth"
        )

        result, records = evaluate(
            f"Epoch_{epoch}",
            files,
            checkpoint
        )

        results.append(result)
        all_records.extend(records)

    # Select best multiclass checkpoint by PSNR
    best = max(
        results[2:],
        key=lambda r: r["psnr"]
    )

    best_ssim = max(
        results[2:],
        key=lambda r: r["ssim"]
    )

    best_epoch = int(
        best["model"].split("_")[1]
    )

    source = CHECKPOINT_DIR / (
        f"generator_epoch_{best_epoch}.pth"
    )

    shutil.copyfile(
        source,
        BEST_CHECKPOINT
    )

    # Save results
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

    for result in results:

        print(
            f"{result['model']:18s} | "
            f"PSNR: {result['psnr']:.4f} | "
            f"SSIM: {result['ssim']:.4f}"
        )

    print("\n===== BEST CHECKPOINT =====")

    print("Best PSNR model:", best["model"])
    print(f"PSNR: {best['psnr']:.4f} dB")
    print(f"SSIM: {best['ssim']:.4f}")

    print(
        "Best SSIM model:",
        best_ssim["model"]
    )

    print(
        f"Highest SSIM: {best_ssim['ssim']:.4f}"
    )

    print(
        f"PSNR difference vs Bicubic: "
        f"{best['psnr'] - results[0]['psnr']:+.4f} dB"
    )

    print(
        f"SSIM difference vs Bicubic: "
        f"{best['ssim'] - results[0]['ssim']:+.4f}"
    )

    print("\nBest weights saved to:", BEST_CHECKPOINT)
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
