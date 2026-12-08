
import csv
import time
from pathlib import Path

import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

from models.esrgan.rrdbnet import RRDBNet


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET = Path("dataset/test")
CHECKPOINT = Path("weights/generator_pretrained_500.pth")
OUTPUT = Path("results/evaluation_500")

# Set to None to evaluate every test image.
# Start with 10 images per class for a quick check.
LIMIT_PER_CLASS = 10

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
        hr, predicted, data_range=255
    )

    ssim = structural_similarity(
        hr, predicted,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim


def main():

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT)

    model = RRDBNet().to(DEVICE)

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    records = []
    start_time = time.time()

    classes = sorted(
        p for p in DATASET.iterdir()
        if p.is_dir()
    )

    with torch.inference_mode():

        for class_dir in classes:

            files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in
                (".jpg", ".jpeg", ".png")
            )

            if LIMIT_PER_CLASS is not None:
                rng = np.random.default_rng(42)
                indices = rng.choice(
                    len(files),
                    size=min(LIMIT_PER_CLASS, len(files)),
                    replace=False
                )
                files = [files[i] for i in indices]

            print(
                f"\nEvaluating {class_dir.name}: "
                f"{len(files)} images"
            )

            class_records = []

            for index, path in enumerate(files):

                with Image.open(path) as img:
                    hr = TF.to_tensor(img.convert("RGB"))

                # Same degradation as training
                lr = TF.resize(
                    hr,
                    [hr.shape[1] // 4, hr.shape[2] // 4],
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True
                )

                # Bicubic baseline
                bicubic = TF.resize(
                    lr,
                    list(hr.shape[1:]),
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True
                )

                # Generator prediction
                sr = model(
                    lr.unsqueeze(0).to(DEVICE)
                ).squeeze(0)

                hr_np = to_numpy(hr)
                bicubic_np = to_numpy(bicubic)
                sr_np = to_numpy(sr)

                b_psnr, b_ssim = calculate_metrics(
                    hr_np, bicubic_np
                )

                s_psnr, s_ssim = calculate_metrics(
                    hr_np, sr_np
                )

                record = {
                    "class": class_dir.name,
                    "image": path.name,
                    "bicubic_psnr": b_psnr,
                    "bicubic_ssim": b_ssim,
                    "generator_psnr": s_psnr,
                    "generator_ssim": s_ssim
                }

                records.append(record)
                class_records.append(record)

                # Save one visual example per class
                if index == 0:

                    sample_dir = OUTPUT / class_dir.name
                    sample_dir.mkdir(
                        parents=True, exist_ok=True
                    )

                    Image.fromarray(to_numpy(lr)).save(
                        sample_dir / "LR.png"
                    )

                    Image.fromarray(bicubic_np).save(
                        sample_dir / "Bicubic.png"
                    )

                    Image.fromarray(sr_np).save(
                        sample_dir / "SR.png"
                    )

                    Image.fromarray(hr_np).save(
                        sample_dir / "HR.png"
                    )

            if class_records:
                print(
                    "Bicubic PSNR:",
                    round(np.mean([
                        r["bicubic_psnr"]
                        for r in class_records
                    ]), 4)
                )

                print(
                    "Generator PSNR:",
                    round(np.mean([
                        r["generator_psnr"]
                        for r in class_records
                    ]), 4)
                )

    if not records:
        raise RuntimeError("No test images found.")

    # Save individual image results
    csv_path = OUTPUT / "metrics.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n===== FINAL RESULTS =====")
    print("Images evaluated:", len(records))

    for key in [
        "bicubic_psnr",
        "bicubic_ssim",
        "generator_psnr",
        "generator_ssim"
    ]:
        average = np.mean([r[key] for r in records])
        print(f"{key}: {average:.4f}")

    print(
        "Evaluation time:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
