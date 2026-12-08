
import random
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from PIL import Image
import torchvision.transforms.functional as TF

from models.esrgan.rrdbnet import RRDBNet


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET = Path("dataset/validation")

OUTPUT = Path(
    "results/validation_multiclass/visual_comparisons"
)

CHECKPOINT = Path(
    "weights/multiclass/generator_best.pth"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)


def display_image(tensor):

    return (
        tensor.detach()
        .cpu()
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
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

    classes = sorted(
        p for p in DATASET.iterdir()
        if p.is_dir()
    )

    fig, axes = plt.subplots(
        len(classes),
        4,
        figsize=(12, 3 * len(classes))
    )

    titles = [
        "Low Resolution (16x16)",
        "Bicubic (64x64)",
        "GeoEnhance AI (64x64)",
        "Ground Truth (64x64)"
    ]

    with torch.inference_mode():

        for index, class_dir in enumerate(classes):

            files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in
                (".jpg", ".jpeg", ".png")
            )

            path = random.choice(files)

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

            bicubic = TF.resize(
                lr,
                [64, 64],
                interpolation=TF.InterpolationMode.BICUBIC,
                antialias=True
            )

            sr = model(
                lr.unsqueeze(0).to(DEVICE)
            ).squeeze(0)

            images = [lr, bicubic, sr, hr]

            individual_fig, individual_axes = plt.subplots(
                1, 4,
                figsize=(12, 4)
            )

            for col, tensor in enumerate(images):

                image = display_image(tensor)

                axes[index, col].imshow(
                    image,
                    interpolation="nearest"
                )

                axes[index, col].set_xticks([])
                axes[index, col].set_yticks([])

                if index == 0:

                    axes[index, col].set_title(
                        titles[col],
                        fontsize=10
                    )

                individual_axes[col].imshow(
                    image,
                    interpolation="nearest"
                )

                individual_axes[col].set_title(
                    titles[col],
                    fontsize=10
                )

                individual_axes[col].axis("off")

            axes[index, 0].set_ylabel(
                class_dir.name,
                fontsize=10
            )

            individual_fig.suptitle(
                f"{class_dir.name} - Visual Comparison"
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
        "GeoEnhance AI - Satellite Image Super-Resolution",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )

    fig.savefig(
        OUTPUT / "all_classes_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nVisual comparisons completed.")
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
