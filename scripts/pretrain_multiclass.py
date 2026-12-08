
import csv
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    Subset,
    ConcatDataset
)

from models.esrgan.rrdbnet import RRDBNet
from scripts.sr_dataset import SatelliteSRDataset


# Configuration
SEED = 42
IMAGES_PER_CLASS = 1000
BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 1e-4

TRAIN_ROOT = Path("dataset/train")

CHECKPOINT = Path(
    "weights/generator_pretrained_500.pth"
)

OUTPUT_DIR = Path("weights/multiclass")
RESULTS_DIR = Path("results/multiclass")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--benchmark",
        action="store_true"
    )

    args = parser.parse_args()

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Prepare balanced dataset
    class_datasets = []

    classes = sorted(
        p for p in TRAIN_ROOT.iterdir()
        if p.is_dir()
    )

    if len(classes) != 10:
        raise ValueError("Expected 10 classes.")

    rng = torch.Generator().manual_seed(SEED)

    print("\nPreparing training dataset...")

    for class_dir in classes:

        dataset = SatelliteSRDataset(
            root_dir=str(class_dir)
        )

        dataset.files.sort()

        if len(dataset) < IMAGES_PER_CLASS:
            raise ValueError(
                f"Insufficient images: {class_dir.name}"
            )

        indices = torch.randperm(
            len(dataset),
            generator=rng
        )[:IMAGES_PER_CLASS].tolist()

        subset = Subset(dataset, indices)

        class_datasets.append(subset)

        print(
            f"{class_dir.name}: "
            f"{len(subset)} images"
        )

    train_dataset = ConcatDataset(
        class_datasets
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(SEED)
    )

    print("\nTotal images:", len(train_dataset))
    print("Batches per epoch:", len(train_loader))

    # Load existing generator
    model = RRDBNet().to(device)

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=device,
            weights_only=True
        )
    )

    print("Pretrained weights loaded successfully.")

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Model parameters:", parameters)

    # Benchmark mode
    if args.benchmark:

        print("\n===== BENCHMARK MODE =====")

        model.train()

        warmup_batches = 5
        measured_batches = 30

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for batch, (lr, hr) in enumerate(
            train_loader, start=1
        ):

            if batch == warmup_batches + 1:

                if device.type == "cuda":
                    torch.cuda.synchronize()

                start = time.perf_counter()

            lr = lr.to(device)
            hr = hr.to(device)

            optimizer.zero_grad(set_to_none=True)

            sr = model(lr)

            loss = criterion(sr, hr)

            loss.backward()
            optimizer.step()

            if batch == warmup_batches + measured_batches:
                break

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        seconds_per_batch = elapsed / measured_batches

        epoch_minutes = (
            seconds_per_batch * len(train_loader)
        ) / 60

        print("\n===== BENCHMARK RESULTS =====")

        print(
            f"Time per batch: "
            f"{seconds_per_batch:.4f} seconds"
        )

        print(
            f"Estimated epoch time: "
            f"{epoch_minutes:.2f} minutes"
        )

        print(
            f"Estimated total training time: "
            f"{epoch_minutes * EPOCHS:.2f} minutes"
        )

        if device.type == "cuda":

            allocated = (
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

            reserved = (
                torch.cuda.max_memory_reserved()
                / 1024**2
            )

            print(
                f"Peak allocated GPU memory: "
                f"{allocated:.2f} MB"
            )

            print(
                f"Peak reserved GPU memory: "
                f"{reserved:.2f} MB"
            )

        print("Benchmark complete.")
        print("No model weights were saved.")

        return

    # Full training
    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    log_path = RESULTS_DIR / "training_loss.csv"

    if log_path.exists() or any(
        OUTPUT_DIR.glob("*.pth")
    ):
        raise FileExistsError(
            "Previous multiclass results exist. "
            "Use a new output directory."
        )

    total_start = time.perf_counter()

    print("\n===== TRAINING STARTED =====")

    with open(log_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "average_l1_loss",
            "time_seconds"
        ])

        for epoch in range(1, EPOCHS + 1):

            model.train()

            running_loss = 0.0

            epoch_start = time.perf_counter()

            for batch, (lr, hr) in enumerate(
                train_loader, start=1
            ):

                lr = lr.to(device)
                hr = hr.to(device)

                optimizer.zero_grad(set_to_none=True)

                sr = model(lr)

                loss = criterion(sr, hr)

                loss.backward()

                optimizer.step()

                running_loss += loss.item()

                if batch % 50 == 0:

                    print(
                        f"Epoch [{epoch}/{EPOCHS}] "
                        f"Batch [{batch}/{len(train_loader)}] "
                        f"Loss: {loss.item():.5f}"
                    )

            average_loss = (
                running_loss / len(train_loader)
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            epoch_time = (
                time.perf_counter() - epoch_start
            )

            print(
                f"\nEpoch {epoch} completed."
            )

            print(
                f"Average L1 Loss: "
                f"{average_loss:.5f}"
            )

            print(
                f"Epoch time: "
                f"{epoch_time / 60:.2f} minutes"
            )

            torch.save(
                model.state_dict(),
                OUTPUT_DIR /
                f"generator_epoch_{epoch}.pth"
            )

            writer.writerow([
                epoch,
                average_loss,
                epoch_time
            ])

            file.flush()

            print("Checkpoint saved.\n")

    torch.save(
        model.state_dict(),
        OUTPUT_DIR /
        "generator_multiclass_final.pth"
    )

    total_time = (
        time.perf_counter() - total_start
    )

    print("\n===== TRAINING COMPLETE =====")

    print(
        f"Total training time: "
        f"{total_time / 60:.2f} minutes"
    )

    print("Model saved to:", OUTPUT_DIR)
    print("Training log:", log_path)


if __name__ == "__main__":
    main()
