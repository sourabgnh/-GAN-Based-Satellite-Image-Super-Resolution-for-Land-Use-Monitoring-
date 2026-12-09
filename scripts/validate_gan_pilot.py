
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import torchvision.transforms.functional as TF

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.esrgan.rrdbnet import RRDBNet


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET = Path("dataset/validation")

CHECKPOINT = Path(
    "weights/gan/pilot/generator_epoch_1.pth"
)

OUTPUT = Path("results/gan/pilot")

OUTPUT.mkdir(parents=True, exist_ok=True)


def to_numpy(tensor):

    return (
        tensor.detach()
        .cpu()
        .clamp(0, 1)
        .permute(1, 2, 0)
        .mul(255)
        .round()
        .numpy()
        .astype(np.uint8)
    )


def main():

    print("Device:", DEVICE)

    model = RRDBNet().to(DEVICE)

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    rows = []

    start = time.perf_counter()

    with torch.inference_mode():

        for class_dir in sorted(DATASET.iterdir()):

            if not class_dir.is_dir():
                continue

            class_results = []

            files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in
                (".jpg", ".jpeg", ".png")
            )

            for path in files:

                with Image.open(path) as img:

                    hr = TF.to_tensor(
                        img.convert("RGB")
                    )

                lr = TF.resize(
                    hr,
                    [16, 16],
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True
                )

                sr = model(
                    lr.unsqueeze(0).to(DEVICE)
                ).squeeze(0)

                hr_np = to_numpy(hr)
                sr_np = to_numpy(sr)

                psnr = peak_signal_noise_ratio(
                    hr_np,
                    sr_np,
                    data_range=255
                )

                ssim = structural_similarity(
                    hr_np,
                    sr_np,
                    data_range=255,
                    channel_axis=2
                )

                rows.append([
                    class_dir.name,
                    path.name,
                    psnr,
                    ssim
                ])

                class_results.append([
                    psnr,
                    ssim
                ])

            averages = np.mean(
                class_results,
                axis=0
            )

            print(
                f"{class_dir.name:24s} | "
                f"PSNR: {averages[0]:.4f} | "
                f"SSIM: {averages[1]:.4f}"
            )

    mean_psnr = np.mean([
        row[2] for row in rows
    ])

    mean_ssim = np.mean([
        row[3] for row in rows
    ])

    with open(
        OUTPUT / "validation_metrics.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class",
            "image",
            "psnr",
            "ssim"
        ])

        writer.writerows(rows)

    print("\n===== PILOT VALIDATION RESULTS =====")

    print("Images evaluated:", len(rows))

    print(f"Pilot PSNR: {mean_psnr:.4f} dB")
    print(f"Pilot SSIM: {mean_ssim:.4f}")

    print(
        f"PSNR change vs pretrained: "
        f"{mean_psnr - 33.7936682241799:+.4f} dB"
    )

    print(
        f"SSIM change vs pretrained: "
        f"{mean_ssim - 0.8313413977365732:+.4f}"
    )

    print(
        f"Validation time: "
        f"{time.perf_counter() - start:.2f} seconds"
    )


if __name__ == "__main__":
    main()
