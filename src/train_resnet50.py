import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from resnet50_model import NUM_CLASSES, build_resnet50, resnet50_transforms
from train_ham10000 import CLASSES, load_splits


# set seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SkinDataset(Dataset):
    def __init__(self, df, training=False):
        self.paths = df['path'].tolist()
        self.labels = df['label'].tolist()
        self.transform = resnet50_transforms(training=training)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        x = self.transform(img)
        return x, self.labels[idx]


def evaluate(model, loader, device):
    """Returns (y_true, y_pred, mean unweighted cross-entropy)."""
    model.eval()
    y_true = []
    y_pred = []
    total_loss = 0.0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            total_loss += F.cross_entropy(logits, y.to(device), reduction='sum').item()
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            y_true.extend(y.tolist())
            y_pred.extend(preds)

    return y_true, y_pred, total_loss / max(len(y_true), 1)


def subsample_train(train_df, fraction, seed):
    """Stratified subset of the training split (at least one image per class)."""
    if fraction >= 1.0:
        return train_df
    parts = [g.sample(n=max(1, round(len(g) * fraction)), random_state=seed)
             for _, g in train_df.groupby('label')]
    return pd.concat(parts).reset_index(drop=True)


def main(args):
    set_seed(args.seed)
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "best_resnet50.pt"

    train_df, val_df, test_df = load_splits(args.data_dir, split_dir=args.split_dir)
    train_df = subsample_train(train_df, args.train_fraction, args.seed)
    print(f"Using {device} | train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    train_s = train_df[["image_id", "lesion_id", "dx"]].copy()
    train_s["split"] = "train"
    val_s = val_df[["image_id", "lesion_id", "dx"]].copy()
    val_s["split"] = "validation"
    test_s = test_df[["image_id", "lesion_id", "dx"]].copy()
    test_s["split"] = "test"
    
    splits_df = pd.concat([train_s, val_s, test_s], ignore_index=True)
    splits_df.to_csv(args.output_dir / "splits.csv", index=False)

    train_ds = SkinDataset(train_df, training=not args.no_augment)
    val_ds = SkinDataset(val_df, training=False)
    test_ds = SkinDataset(test_df, training=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = build_resnet50(pretrained=True)
    model = model.to(device)

    # setup optimizer and freeze layers if not fine-tuning everything
    if args.fine_tune_all:
        backbone_params = []
        for n, p in model.named_parameters():
            if not n.startswith(("layer4", "fc")):
                backbone_params.append(p)
        
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': 1e-5},
            {'params': model.layer4.parameters(), 'lr': 1e-4},
            {'params': model.fc.parameters(), 'lr': 1e-3}
        ], weight_decay=1e-4)
    else:
        for name, param in model.named_parameters():
            if name.startswith(("layer4", "fc")):
                param.requires_grad = True
            else:
                param.requires_grad = False
                
        optimizer = torch.optim.AdamW([
            {'params': model.layer4.parameters(), 'lr': 1e-4},
            {'params': model.fc.parameters(), 'lr': 1e-3}
        ], weight_decay=1e-4)

    # Learning rate scheduler: linear warmup then cosine decay (skipped with --no-schedule)
    if args.no_schedule:
        scheduler = None
    else:
        warmup_epochs = args.warmup_epochs
        cosine_epochs = max(args.epochs - warmup_epochs, 1)

        warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=1e-6)
        scheduler = SequentialLR(optimizer,schedulers=[warmup_scheduler, cosine_scheduler],milestones=[warmup_epochs])

    counts = np.bincount(train_df["label"], minlength=NUM_CLASSES)
    weights = len(train_df) / (NUM_CLASSES * counts)
    class_weights = torch.FloatTensor(weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_f1 = 0.0
    history = []

    # training loop
    for epoch in range(1, args.epochs + 1):
        if args.fine_tune_all:
            model.train()
        else:
            model.eval()
            model.layer4.train()
            model.fc.train()

        # running training metrics (train mode, with augmentation; unweighted CE so it is
        # comparable with the validation loss)
        train_loss_sum = 0.0
        train_true, train_pred = [], []

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            train_loss_sum += F.cross_entropy(out.detach(), y, reduction='sum').item()
            train_true.extend(y.cpu().tolist())
            train_pred.extend(out.detach().argmax(dim=1).cpu().tolist())

        train_loss = train_loss_sum / len(train_true)
        train_acc = accuracy_score(train_true, train_pred)
        train_f1 = f1_score(train_true, train_pred, average='macro', zero_division=0)

        # validate
        y_true, y_pred, val_loss = evaluate(model, val_loader, device)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'train_macro_f1': train_f1,
            'validation_loss': val_loss,
            'validation_accuracy': val_acc,
            'validation_macro_f1': val_f1
        })
        current_lrs = [f"{g['lr']:.2e}" for g in optimizer.param_groups]
        print(f"Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.4f} - train_f1: {train_f1:.4f} "
              f"- val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - val_f1: {val_f1:.4f} - lr: {current_lrs}")

        # save best model based on macro F1
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_val_macro_f1': best_f1,
                'classes': CLASSES
            }, ckpt_path)

        if scheduler is not None:
            scheduler.step()

    df_hist = pd.DataFrame(history)
    df_hist.to_csv(args.output_dir / "validation_metrics.csv", index=False)

    # test set
    if args.evaluate_test:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        y_true, y_pred, _ = evaluate(model, test_loader, device)

        acc = accuracy_score(y_true, y_pred)
        print(f"\nBest epoch: {ckpt['epoch']} | Test acc: {acc:.4f}")
        print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3, zero_division=0))

        rep = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
        pd.DataFrame(rep).transpose().to_csv(args.output_dir / "test_classification_report.csv")

        cm = confusion_matrix(y_true, y_pred)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(args.output_dir / "test_confusion_matrix.csv")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/resnet50"))
    parser.add_argument("--fine-tune-all", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--no-schedule", action="store_true",
                        help="keep the peak learning rates for every epoch (no warmup or cosine decay)")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="use a stratified fraction of the training split (overfitting demo)")
    parser.add_argument("--no-augment", action="store_true",
                        help="disable flip augmentation on the training images")
    parser.add_argument("--evaluate-test", action="store_true")
    
    args = parser.parse_args()
    main(args)