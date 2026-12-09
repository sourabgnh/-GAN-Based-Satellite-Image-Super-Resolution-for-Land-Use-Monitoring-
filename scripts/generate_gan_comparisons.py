
import random
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF

from models.esrgan.rrdbnet import RRDBNet
from scripts.validate_checkpoints import (
    to_numpy,
    calculate_metrics
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET = Path("dataset/validation")
OUTPUT = Path("results/gan/visual_comparisons")

CHECKPOINTS = {
    "Pretrained RRDB":
        "weights/multiclass/generator_best.pth",

    "Pilot GAN":
        "weights/gan/pilot/generator_epoch_1.pth",

    "Full GAN (Epoch 3)":
        "weights/gan/full/generator_best.pth"
}

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)


def load_model(checkpoint):

    model = RRDBNet().to(DEVICE)

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    return model


def main():

    print("Device:", DEVICE)

    models = {
        name: load_model(path)
        for name, path in CHECKPOINTS.items()
    }

    classes = sorted(
        p for p in DATASET.iterdir()
        if p.is_dir()
    )

    titles = [
        "Low Resolution",
        "Bicubic",
        "Pretrained RRDB",
        "Pilot GAN",
        "Full GAN (Epoch 3)",
        "Ground Truth"
    ]

    fig, axes = plt.subplots(
        len(classes), 6,
        figsize=(18, 3 * len(classes))
    )

    with torch.inference_mode():

        for index, class_dir in enumerate(classes):

            files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in
                (".jpg", ".jpeg", ".png")
            )

            path = random.choice(files)

            with Image.open(path) as img:
                hr = TF.to_tensor(img.convert("RGB"))

            lr = TF.resize(
                hr, [16, 16],
                interpolation=TF.InterpolationMode.BICUBIC,
                antialias=True
            )

            bicubic = TF.resize(
                lr, [64, 64],
                interpolation=TF.InterpolationMode.BICUBIC,
                antialias=True
            )

            images = [lr, bicubic]

            for model in models.values():

                sr = model(
                    lr.unsqueeze(0).to(DEVICE)
                ).squeeze(0)

                images.append(sr)

            images.append(hr)

            individual_fig, individual_axes = plt.subplots(
                1, 6, figsize=(18, 4)
            )

            for col, tensor in enumerate(images):

                image = to_numpy(tensor)

                title = titles[col]

                if col == 0:
                    title += "\n16x16"

                elif col == 5:
                    title += "\n64x64"

                else:
                    psnr, ssim = calculate_metrics(
                        to_numpy(hr), image
                    )

                    title += (
                        f"\nPSNR: {psnr:.2f} dB"
                        f"\nSSIM: {ssim:.4f}"
                    )

                axes[index, col].imshow(
                    image, interpolation="nearest"
                )

                axes[index, col].set_xticks([])
                axes[index, col].set_yticks([])
                axes[index, col].set_title(
                    title, fontsize=9
                )

                individual_axes[col].imshow(
                    image, interpolation="nearest"
                )

                individual_axes[col].set_title(
                    title, fontsize=10
                )

                individual_axes[col].axis("off")

            axes[index, 0].set_ylabel(
                class_dir.name, fontsize=10
            )

            individual_fig.suptitle(
                f"{class_dir.name} - Model Comparison"
            )

            individual_fig.tight_layout()

            individual_fig.savefig(
                OUTPUT / f"{class_dir.name}_comparison.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(individual_fig)

            print(
                f"Generated: {class_dir.name} | {path.name}"
            )

    fig.suptitle(
        "GeoEnhance AI - GAN Visual Comparison",
        fontsize=18
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    fig.savefig(
        OUTPUT / "all_classes_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nGAN visual comparisons completed.")
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
