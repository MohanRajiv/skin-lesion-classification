
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, precision_score

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL = CLASSES.index("mel")


def summarize(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(len(CLASSES)), zero_division=0)}


def lesion_bootstrap(y_true, y_pred, lesion_ids, n_boot=2000, seed=0):
    """Resample whole lesions (images of one lesion stay together). Returns 95% CIs."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(y_true))).groupby(np.asarray(lesion_ids)).apply(np.array).tolist()
    stats = {"accuracy": [], "macro_f1": [], **{f"recall_{c}": [] for c in CLASSES}}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        t, p = y_true[idx], y_pred[idx]
        s = summarize(t, p)
        stats["accuracy"].append(s["accuracy"]); stats["macro_f1"].append(s["macro_f1"])
        rec = recall_score(t, p, labels=range(len(CLASSES)), average=None, zero_division=0)
        for c, r in zip(CLASSES, rec):
            stats[f"recall_{c}"].append(r)
    rows = []
    for k, v in stats.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append({"metric": k, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def predict_with_mel_threshold(probs, thr):
    """Predict mel when P(mel) >= thr, otherwise the argmax over the other classes."""
    probs = np.asarray(probs)
    others = probs.copy(); others[:, MEL] = -1.0
    pred = others.argmax(axis=1)
    pred[probs[:, MEL] >= thr] = MEL
    return pred


def pick_mel_threshold(val_true, val_probs, target_recall):
    """Largest threshold whose validation melanoma recall is >= target_recall."""
    val_true = np.asarray(val_true)
    for thr in np.linspace(0.95, 0.02, 94):
        pred = predict_with_mel_threshold(val_probs, thr)
        if recall_score(val_true == MEL, pred == MEL, zero_division=0) >= target_recall:
            return float(thr)
    return 0.02


def get_probs(model, loader, device):
    import torch
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            ys.extend(y.tolist())
    return np.array(ys), np.concatenate(ps)


def main(args):
    import torch
    from torch.utils.data import DataLoader
    from resnet50_model import build_resnet50
    from train_resnet50 import SkinDataset
    from train_ham10000 import load_splits

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = load_splits(args.data_dir, split_dir=args.split_dir)
    model = build_resnet50(pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded {args.checkpoint} (best epoch {ckpt.get('epoch')})")

    def loader(df):
        return DataLoader(SkinDataset(df, training=False), batch_size=args.batch_size, shuffle=False)

    out = {}
    for name, df in (("train", train_df), ("validation", val_df), ("test", test_df)):
        y, p = get_probs(model, loader(df), device)
        out[name] = (y, p)
        print(name, summarize(y, p.argmax(1)))

    gap = pd.DataFrame([{"split": n, **summarize(y, p.argmax(1))} for n, (y, p) in out.items()])
    gap.to_csv(args.output_dir / "gap_train_val_test.csv", index=False)

    ty, tp = out["test"]; tpred = tp.argmax(1)
    pd.DataFrame(confusion_matrix(ty, tpred, labels=range(len(CLASSES))), index=CLASSES, columns=CLASSES) \
        .to_csv(args.output_dir / "test_confusion_matrix.csv")
    lesion_bootstrap(ty, tpred, test_df["lesion_id"].values, args.n_boot) \
        .to_csv(args.output_dir / "test_bootstrap_ci.csv", index=False)

    vy, vp = out["validation"]
    rows = []
    for target in (0.5, 0.6, 0.7, 0.8):
        thr = pick_mel_threshold(vy, vp, target)
        pred = predict_with_mel_threshold(tp, thr)
        rows.append({"target_val_recall": target, "threshold": thr,
                     "test_mel_recall": recall_score(ty == MEL, pred == MEL, zero_division=0),
                     "test_mel_precision": precision_score(ty == MEL, pred == MEL, zero_division=0),
                     "test_macro_f1": summarize(ty, pred)["macro_f1"]})
    pd.DataFrame(rows).to_csv(args.output_dir / "test_melanoma_threshold.csv", index=False)
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/resnet50/best_resnet50.pt"))
    ap.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/resnet50_analysis"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=2000)
    main(ap.parse_args())
