#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validate an ensemble of checkpoints on the Fakeddit validation TSV and write:
- ensemble_report.json (acc, macro_f1, ECE before/after temp scaling, T, Acc@~80% cov)
- probs.npy (post-calibrated ensemble probabilities, shape [N, C])
- labels.npy (gold labels, shape [N])
- reliability_ensemble.png, risk_coverage_ensemble.png

Assumes checkpoints were trained with the TinyMM architecture from smoke_test_fakeddit.py
(using ResNet-18 image tower). We accept --image_backbone for compatibility but ignore it
(resnet18 is used to match the training checkpoints).

Usage (example):
  TOKENIZERS_PARALLELISM=false python -u ensemble_validate.py \
    --tsv "/home/hollo/datasets/fakeddit/multimodal_only_samples/multimodal_validate.tsv" \
    --img_root "/home/hollo/datasets/fakeddit/images" \
    --label_space 6 \
    --ckpts runs/deb-v3b-full-e12-bs192-imgunfreeze-ws0-seed43/best.pt \
            runs/deb-v3b-full-e12-bs192-imgunfreeze-ws0-seed44/best.pt \
            runs/deb-v3b-full-e12-bs192-imgunfreeze-ws0-seed45/best.pt \
    --text_model microsoft/deberta-v3-base \
    --image_backbone resnet18 \
    --batch_size 192 --max_len 64 --num_workers 14 --prefetch_factor 4 --amp 1 \
    --outdir runs/ensemble-6way-seeds-43_44_45
"""
import os, json, argparse, numpy as np
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = 2_000_000_000  # silence PIL DecompressionBomb warnings

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModel

# Reuse your dataset & collate from the training script to avoid drift.
from smoke_test_fakeddit import FakedditTinyDataset, collate, TinyMM


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (lower is better)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    N = len(labels)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi)
        if not np.any(m):
            continue
        acc_bin = (pred[m] == labels[m]).mean()
        conf_bin = conf[m].mean()
        e += (m.sum() / N) * abs(acc_bin - conf_bin)
    return float(e)


def reliability_plot(probs: np.ndarray, labels: np.ndarray, out_path: str, n_bins: int = 15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, accs, confs = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi)
        if not np.any(m):
            continue
        xs.append((lo + hi) / 2)
        accs.append((pred[m] == labels[m]).mean())
        confs.append(conf[m].mean())
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect")
    plt.plot(xs, accs, label="Accuracy")
    plt.plot(xs, confs, label="Confidence")
    plt.bar(xs, np.array(accs) - np.array(confs), width=1.0 / n_bins, alpha=0.35, label="Gap")
    plt.xlabel("Confidence"); plt.ylabel("Value"); plt.title("Reliability")
    plt.legend(); plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def risk_coverage(probs: np.ndarray, labels: np.ndarray, out_path: str):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    order = np.argsort(-conf)
    corr = correct[order]
    cov = np.arange(1, len(corr) + 1) / len(corr)
    acc_at_cov = np.cumsum(corr) / np.arange(1, len(corr) + 1)
    risk = 1.0 - acc_at_cov
    plt.figure(figsize=(5, 5))
    plt.plot(cov, risk)
    plt.xlabel("Coverage"); plt.ylabel("Risk (1-acc)"); plt.title("Risk–Coverage")
    plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


@torch.no_grad()
def predict_probs(model, loader, device) -> np.ndarray:
    model.eval()
    all_probs = []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        imgs = batch["images"].to(device, non_blocking=True)
        logits = model(ids, mask, imgs)
        all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def build_model(num_classes: int, text_model: str, device: torch.device):
    """Build TinyMM exactly like training (ResNet-18 image tower)."""
    txt_enc = AutoModel.from_pretrained(text_model)
    model = TinyMM(
        num_classes=num_classes,
        freeze_text=False,
        freeze_image=False,
        partial_unfreeze_image=False,  # not relevant at eval time
        txt_enc=txt_enc
    ).to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, type=str)
    ap.add_argument("--img_root", required=True, type=str)
    ap.add_argument("--label_space", required=True, type=int, choices=[2, 3, 6])
    ap.add_argument("--ckpts", nargs="+", required=True, help="Paths to best.pt files")
    ap.add_argument("--text_model", default="microsoft/deberta-v3-base")
    ap.add_argument("--image_backbone", default="resnet18", help="Accepted for compatibility; ignored (resnet18).")
    ap.add_argument("--batch_size", type=int, default=192)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--prefetch_factor", type=int, default=2)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--outdir", required=True, type=str)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device={device} | ckpts={len(args.ckpts)}")

    # Dataset & loader
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    ds = FakedditTinyDataset(
        args.tsv, args.img_root,
        label_space=args.label_space, max_rows=None,
        tokenizer=tokenizer, max_len=args.max_len
    )
    pin = device.type == "cuda"
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        pin_memory=pin, collate_fn=collate
    )

    labels = np.array([int(ds.labels[i]) for i in ds.idxs])

    # Per-ckpt probabilities
    probs_list = []
    for ck in args.ckpts:
        print(f"[Eval] {ck}")
        model = build_model(args.label_space, args.text_model, device)
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"], strict=False)
        with torch.cuda.amp.autocast(enabled=bool(args.amp)):
            p = predict_probs(model, loader, device)
        probs_list.append(p)

    # Simple average ensemble
    p_ens = np.mean(probs_list, axis=0).astype(np.float64)
    # guard against underflow to exact zeros; renormalize rows
    p_ens = np.clip(p_ens, 1e-12, 1.0)
    p_ens = p_ens / p_ens.sum(axis=1, keepdims=True)

    pred = p_ens.argmax(1)
    acc = float((pred == labels).mean())
    try:
        from sklearn.metrics import f1_score
        mf1 = float(f1_score(labels, pred, average="macro"))
    except Exception:
        mf1 = float("nan")

    # Temperature scaling — logits are a CONSTANT (no grad), only T is learnable
    logits_like = np.log(p_ens)  # already clipped
    device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logits_t = torch.tensor(logits_like, dtype=torch.float32, device=device_t)  # requires_grad=False (constant)
    labels_t = torch.tensor(labels, dtype=torch.long, device=device_t)

    ece_before = ece(p_ens.astype(np.float32), labels, n_bins=15)

    Tparam = torch.nn.Parameter(torch.ones((), device=device_t))
    opt = torch.optim.LBFGS([Tparam], lr=0.01, max_iter=50)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits_t / Tparam.clamp_min(1e-3), labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    Tval = float(Tparam.detach().cpu().item())

    with torch.no_grad():
        p_post = torch.softmax(logits_t / Tparam.clamp_min(1e-3), dim=-1).cpu().numpy()

    ece_after = ece(p_post.astype(np.float32), labels, n_bins=15)

    # Acc@~80% coverage (confidence thresholding on calibrated probs)
    conf = p_post.max(1)
    order = np.argsort(-conf)
    corr = (p_post.argmax(1) == labels).astype(float)[order]
    cov = np.arange(1, len(conf) + 1) / len(conf)
    idx_80 = int(np.argmin(np.abs(cov - 0.80)))
    acc_at_80 = float(np.mean(corr[:idx_80 + 1]))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Save arrays and plots
    np.save(outdir / "probs.npy", p_post.astype(np.float32))
    np.save(outdir / "labels.npy", labels.astype(np.int64))
    reliability_plot(p_post, labels, str(outdir / "reliability_ensemble.png"))
    risk_coverage(p_post, labels, str(outdir / "risk_coverage_ensemble.png"))

    report = {
        "ckpts": args.ckpts,
        "text_model": args.text_model,
        "label_space": args.label_space,
        "acc": acc,
        "macro_f1": mf1,
        "temperature": Tval,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "acc_at_80pct_coverage": acc_at_80,
    }
    with open(outdir / "ensemble_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("[Ensemble] Acc={:.4f} | Macro-F1={:.4f} | ECE {:.4f} → {:.4f} (T={:.3f}) | Acc@~80%Cov={:.3f}".format(
        acc, mf1, ece_before, ece_after, Tval, acc_at_80))
    print(f"[Written] {outdir/'ensemble_report.json'}")
    print(f"[Written] {outdir/'probs.npy'}")
    print(f"[Written] {outdir/'labels.npy'}")
    print(f"[Written] {outdir/'reliability_ensemble.png'}")
    print(f"[Written] {outdir/'risk_coverage_ensemble.png'}")


if __name__ == "__main__":
    main()
