
import csv
import time
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader, Subset, ConcatDataset
)

from scripts.sr_dataset import SatelliteSRDataset
from models.esrgan.rrdbnet import RRDBNet
from models.esrgan.discriminator import Discriminator


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42
BATCH_SIZE = 2

G_LR = 1e-5
D_LR = 5e-6

ADV_WEIGHT = 0.001

TRAIN_ROOT = Path("dataset/train")

PRETRAINED = Path(
    "weights/multiclass/generator_best.pth"
)


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def build_dataset(images_per_class):

    subsets = []

    rng = torch.Generator().manual_seed(SEED)

    for class_dir in sorted(TRAIN_ROOT.iterdir()):

        if not class_dir.is_dir():
            continue

        dataset = SatelliteSRDataset(
            str(class_dir)
        )

        dataset.files.sort()

        indices = torch.randperm(
            len(dataset),
            generator=rng
        )[:images_per_class].tolist()

        subsets.append(
            Subset(dataset, indices)
        )

        print(
            class_dir.name,
            ":", len(indices)
        )

    return ConcatDataset(subsets)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed()

    if args.pilot:

        images_per_class = 100
        epochs = 1
        run_name = "pilot"

    else:

        images_per_class = 500
        epochs = 5
        run_name = "full"

    weights_dir = Path("weights/gan") / run_name
    results_dir = Path("results/gan") / run_name

    if weights_dir.exists() or results_dir.exists():

        raise FileExistsError(
            "Run folders already exist. "
            "Preserve them before starting another run."
        )

    weights_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)

    print("Device:", DEVICE)
    print("Training mode:", run_name)

    dataset = build_dataset(images_per_class)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
        generator=torch.Generator().manual_seed(SEED)
    )

    print("Training images:", len(dataset))
    print("Batches per epoch:", len(loader))

    generator = RRDBNet().to(DEVICE)

    generator.load_state_dict(
        torch.load(
            PRETRAINED,
            map_location=DEVICE,
            weights_only=True
        )
    )

    discriminator = Discriminator().to(DEVICE)

    print("Pretrained generator loaded.")

    pixel_loss = nn.L1Loss()
    adversarial_loss = nn.BCEWithLogitsLoss()

    g_optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=G_LR,
        betas=(0.9, 0.999)
    )

    d_optimizer = torch.optim.Adam(
        discriminator.parameters(),
        lr=D_LR,
        betas=(0.9, 0.999)
    )

    log_path = results_dir / "training_log.csv"

    total_start = time.perf_counter()

    with open(log_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "generator_loss",
            "pixel_loss",
            "adversarial_loss",
            "discriminator_loss",
            "d_real_probability",
            "d_fake_probability",
            "time_seconds"
        ])

        for epoch in range(1, epochs + 1):

            generator.train()

            totals = np.zeros(6)

            start = time.perf_counter()

            print(f"\n===== EPOCH {epoch}/{epochs} =====")

            for step, (lr, hr) in enumerate(
                loader, start=1
            ):

                lr = lr.to(DEVICE)
                hr = hr.to(DEVICE)

                # Generate super-resolution image

                sr = generator(lr)

                # Train discriminator

                discriminator.train()
                discriminator.requires_grad_(True)

                d_optimizer.zero_grad(set_to_none=True)

                real_logits = discriminator(hr)

                fake_logits = discriminator(
                    sr.detach().clamp(0, 1)
                )

                d_real = adversarial_loss(
                    real_logits,
                    torch.full_like(real_logits, 0.9)
                )

                d_fake = adversarial_loss(
                    fake_logits,
                    torch.zeros_like(fake_logits)
                )

                d_loss = 0.5 * (d_real + d_fake)

                d_loss.backward()
                d_optimizer.step()

                # Train generator

                discriminator.requires_grad_(False)
                discriminator.eval()

                g_optimizer.zero_grad(set_to_none=True)

                g_pixel = pixel_loss(sr, hr)

                fake_logits_g = discriminator(
                    sr.clamp(0, 1)
                )

                g_adv = adversarial_loss(
                    fake_logits_g,
                    torch.ones_like(fake_logits_g)
                )

                g_loss = g_pixel + ADV_WEIGHT * g_adv

                if not torch.isfinite(g_loss).item():
                    raise RuntimeError(
                        "Non-finite generator loss detected."
                    )

                if not torch.isfinite(d_loss).item():
                    raise RuntimeError(
                        "Non-finite discriminator loss detected."
                    )

                g_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    generator.parameters(),
                    max_norm=1.0
                )

                g_optimizer.step()

                real_prob = torch.sigmoid(
                    real_logits.detach()
                ).mean().item()

                fake_prob = torch.sigmoid(
                    fake_logits.detach()
                ).mean().item()

                totals += [
                    g_loss.item(),
                    g_pixel.item(),
                    g_adv.item(),
                    d_loss.item(),
                    real_prob,
                    fake_prob
                ]

                if step % 50 == 0:

                    print(
                        f"Batch {step}/{len(loader)} | "
                        f"G: {g_loss.item():.5f} | "
                        f"Pixel: {g_pixel.item():.5f} | "
                        f"Adv: {g_adv.item():.5f} | "
                        f"D: {d_loss.item():.5f} | "
                        f"Real: {real_prob:.3f} | "
                        f"Fake: {fake_prob:.3f}"
                    )

            averages = totals / len(loader)

            elapsed = time.perf_counter() - start

            writer.writerow([
                epoch,
                *averages.tolist(),
                elapsed
            ])

            file.flush()

            torch.save(
                generator.state_dict(),
                weights_dir / f"generator_epoch_{epoch}.pth"
            )

            torch.save(
                discriminator.state_dict(),
                weights_dir / f"discriminator_epoch_{epoch}.pth"
            )

            torch.save({
                "epoch": epoch,
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "g_optimizer": g_optimizer.state_dict(),
                "d_optimizer": d_optimizer.state_dict()
            }, weights_dir / "training_state_latest.pth")

            print("\nEpoch completed.")

            print(f"Generator loss: {averages[0]:.5f}")
            print(f"Pixel loss: {averages[1]:.5f}")
            print(f"Adversarial loss: {averages[2]:.5f}")
            print(f"Discriminator loss: {averages[3]:.5f}")
            print(f"Real probability: {averages[4]:.5f}")
            print(f"Fake probability: {averages[5]:.5f}")

            print(
                f"Epoch time: {elapsed / 60:.2f} minutes"
            )

            print("Checkpoints saved.")

    total_time = time.perf_counter() - total_start

    print("\n===== GAN TRAINING COMPLETE =====")

    print(
        f"Total training time: {total_time / 60:.2f} minutes"
    )

    print("Weights:", weights_dir)
    print("Training log:", log_path)

    if DEVICE.type == "cuda":

        print(
            "Peak GPU memory:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**2, 2
            ),
            "MiB"
        )


if __name__ == "__main__":
    main()
