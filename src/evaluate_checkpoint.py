import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader

from train_ham10000 import (
    BATCH_SIZE,
    CLASSES,
    SimpleCNN,
    SkinDataset,
    evaluate,
    load_splits,
)


def main(data_dir, split_dir, checkpoint_path, batch_size):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    _, _, test_df = load_splits(data_dir, split_dir)
    test_loader = DataLoader(
        SkinDataset(test_df),
        batch_size=batch_size,
        num_workers=0,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model = SimpleCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    actual, predicted = evaluate(model, test_loader, device)

    print(f"Test accuracy: {accuracy_score(actual, predicted):.3f}")
    print(classification_report(
        actual,
        predicted,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=3,
        zero_division=0,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a saved baseline CNN checkpoint on the test split."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Folder containing HAM10000_metadata.csv and JPEGs",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory with train.csv, val.csv, and test.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/baseline_cnn/best_ham10000_cnn.pt"),
        help="Path to the saved CNN checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    main(args.data_dir, args.split_dir, args.checkpoint, args.batch_size)
