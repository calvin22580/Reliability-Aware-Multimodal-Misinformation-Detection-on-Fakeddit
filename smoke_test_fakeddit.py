#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tiny multimodal training on Fakeddit (images + titles) with late fusion.
- Supports 2/3/6-way labels (defaults to 6-way)
- Reports accuracy, macro-F1, ECE; runs temperature scaling; selective prediction stats
- AMP + robust checkpointing; detailed batch-level logging

Example:
TOKENIZERS_PARALLELISM=false python -u smoke_test_fakeddit.py \
  --train_tsv "/home/hollo/datasets/fakeddit/multimodal_only_samples/multimodal_train.tsv" \
  --val_tsv   "/home/hollo/datasets/fakeddit/multimodal_only_samples/multimodal_validate.tsv" \
  --image_root "/home/hollo/datasets/fakeddit/images" \
  --label_space 6 --max_train 100000 --max_val 10000 \
  --epochs 12 --batch_size 192 \
  --text_model microsoft/deberta-v3-base \
  --freeze_text 0 --freeze_image 0 --unfreeze_image_last_block 1 \
  --lr_text 2e-5 --lr_img 5e-6 --lr_head 1e-3 \
  --scheduler linear_warmup --warmup_ratio 0.1 \
  --weighted_sampling 1 \
  --num_workers 12 --prefetch_factor 4 --log_interval 100 \
  --ckpt_dir "runs/deb-v3b-100k-e12-bs192-imgunfreeze-ws1-seed43"
"""
import os, sys, argparse, time, json, random, math, warnings, shutil, signal, atexit
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
import torchvision.transforms as T
from torchvision import models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Speed knobs
torch.backends.cudnn.benchmark = True  # allow fastest conv algos
warnings.filterwarnings("once", category=UserWarning)

# ---------------- Losses ----------------

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.5, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.alpha, reduction='none')
        pt = torch.softmax(logits, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
        loss = ((1 - pt).clamp_min(0) ** self.gamma) * ce
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

# ---------------- Helpers ----------------

def resolve_path(p: str) -> str:
    if p is None: return None
    p = str(p)
    candidates = [p]
    try:
        if p.startswith("\\\\wsl$\\Ubuntu"):
            candidates.append(p.replace("\\\\wsl$\\Ubuntu", ""))   # Linux root
            candidates.append(p.replace("\\\\wsl$\\Ubuntu", "/"))  # heuristic
    except Exception:
        pass
    for c in candidates:
        if os.path.exists(c):
            return c
    return p

def find_first(colnames, options):
    for k in options:
        if k in colnames:
            return k
    return None

def find_image_path(row, image_root: str, columns):
    image_root = resolve_path(image_root)
    for cand in ["image_path", "img_path", "image", "img"]:
        if cand in columns:
            p = row[cand]
            if isinstance(p, str) and len(p):
                absolute = p if os.path.isabs(p) else os.path.join(image_root, p)
                if os.path.exists(absolute):
                    return absolute
    for cand in ["image_id", "img_id", "id", "image_name"]:
        if cand in columns:
            val = str(row[cand])
            if val and val != "nan":
                stem = os.path.splitext(val)[0]
                for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
                    candidate = os.path.join(image_root, stem + ext)
                    if os.path.exists(candidate):
                        return candidate
    return None

# ---------------- Dataset ----------------

class FakedditTinyDataset(Dataset):
    def __init__(self, tsv_path: str, image_root: str, label_space: int = 6,
                 max_rows: int = None, tokenizer=None, max_len: int = 64):
        super().__init__()
        tsv_path = resolve_path(tsv_path)
        self.df = pd.read_csv(
            tsv_path, sep="\t", dtype=str, na_values=["", "NA", "NaN", "nan"],
            keep_default_na=True, low_memory=False, quoting=3, on_bad_lines="skip",
        )
        text_col = find_first(self.df.columns, ["clean_title", "title", "text", "post_text", "all_text"])
        if text_col is None:
            raise ValueError("Could not find a text/title column in TSV. Looked for: clean_title, title, text, post_text, all_text")
        self.texts = self.df[text_col].astype(str).fillna("")
        self.image_root = image_root
        self.columns = list(self.df.columns)
        self.label_space = int(label_space)

        # Choose/derive label
        label_col = None
        if self.label_space == 6:
            label_col = find_first(self.df.columns, ["6_way_label", "label6", "label_6way", "label_6"])
        elif self.label_space == 3:
            label_col = find_first(self.df.columns, ["3_way_label", "label3", "label_3way", "label_3"])
        elif self.label_space == 2:
            label_col = find_first(self.df.columns, ["2_way_label", "label2", "label_2way", "label_2", "binary_label"])
        if label_col is None:
            six = find_first(self.df.columns, ["6_way_label", "label6", "label_6way", "label_6"])
            if six is None:
                raise ValueError("Could not find any of 2/3/6-way label columns (e.g., 6_way_label).")
            six_vals = self.df[six].astype(int).values
            if self.label_space == 2:
                y = (six_vals != 0).astype(int)
            elif self.label_space == 3:
                y = np.where(six_vals == 0, 0, np.where(six_vals == 3, 1, 2))
            else:
                y = six_vals
            self.labels = y
        else:
            self.df[label_col] = pd.to_numeric(self.df[label_col], errors="coerce")
            before = len(self.df)
            self.df = self.df.dropna(subset=[label_col]).reset_index(drop=True)
            dropped = before - len(self.df)
            if dropped > 0:
                print(f"[Warn] Dropped {dropped} rows with missing values in '{label_col}'.", flush=True)
            self.df[label_col] = self.df[label_col].astype(int)
            self.texts = self.df[text_col].astype(str).fillna("")
            self.labels = self.df[label_col].values

        idxs = list(range(len(self.df)))
        random.shuffle(idxs)
        if max_rows is not None:
            idxs = idxs[: int(max_rows)]
        self.idxs = idxs

        self.image_paths = []
        for i in self.idxs:
            p = find_image_path(self.df.iloc[i], image_root, self.columns)
            self.image_paths.append(p)

        self.tokenizer = tokenizer
        self.max_len = max_len

        self.img_tf = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        self.missing = sum(1 for p in self.image_paths if p is None or not os.path.exists(str(p)))
        if self.missing:
            print(f"[WARN] {self.missing} / {len(self.idxs)} samples have missing images (blank image will be used).", flush=True)

    def __len__(self): return len(self.idxs)

    def __getitem__(self, k):
        i = self.idxs[k]
        text = self.texts.iloc[i]
        label = int(self.labels[i])

        tok = self.tokenizer(text, padding="max_length", truncation=True,
                             max_length=self.max_len, return_tensors="pt")
        input_ids = tok["input_ids"].squeeze(0)
        attention_mask = tok["attention_mask"].squeeze(0)

        img_path = self.image_paths[k]
        if img_path and os.path.exists(str(img_path)):
            try:
                img = Image.open(str(img_path)).convert("RGB")
            except Exception:
                img = Image.new("RGB", (256, 256), (0, 0, 0))
        else:
            img = Image.new("RGB", (256, 256), (0, 0, 0))
        img = self.img_tf(img)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image": img,
            "label": torch.tensor(label, dtype=torch.long),
        }

# ---------------- Model ----------------
class TinyMM(nn.Module):
    def __init__(self, num_classes: int, txt_dim=None, img_dim=512, hidden=512, dropout=0.1,
                 freeze_text=True, freeze_image=True, partial_unfreeze_image=False,
                 txt_enc=None, image_backbone="resnet18"):
        super().__init__()
        # Text encoder
        self.txt_enc = txt_enc if txt_enc is not None else AutoModel.from_pretrained("distilbert-base-uncased")
        if txt_dim is None:
            txt_dim = int(getattr(self.txt_enc.config, "hidden_size", 768))
        if freeze_text:
            for p in self.txt_enc.parameters():
                p.requires_grad = False

        # Image encoder
        if image_backbone == "resnet50":
            enc = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            real_img_dim = 2048
        else:
            enc = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            real_img_dim = 512
        self.img_enc = enc
        if freeze_image:
            for p in self.img_enc.parameters():
                p.requires_grad = False
        self.img_enc.fc = nn.Identity()
        if partial_unfreeze_image:
            for name, p in self.img_enc.named_parameters():
                if name.startswith('layer4') or name.startswith('fc'):
                    p.requires_grad = True

        # Fusion head
        self.proj_txt = nn.Linear(txt_dim, hidden)
        self.proj_img = nn.Linear(real_img_dim, hidden)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2*hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, input_ids, attention_mask, images):
        txt_out = self.txt_enc(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(txt_out, 'pooler_output') and txt_out.pooler_output is not None:
            txt_feat = txt_out.pooler_output
        else:
            txt_feat = txt_out.last_hidden_state[:, 0, :]
        img_feat = self.img_enc(images)
        t = self.proj_txt(txt_feat)
        v = self.proj_img(img_feat)
        return self.head(torch.cat([t, v], dim=-1))


"""
class TinyMM(nn.Module):
    def __init__(self, num_classes: int, txt_dim=None, img_dim=512, hidden=512, dropout=0.1,
                 freeze_text=True, freeze_image=True, partial_unfreeze_image=False, txt_enc=None):
        super().__init__()
        self.txt_enc = txt_enc if txt_enc is not None else AutoModel.from_pretrained("distilbert-base-uncased")
        if txt_dim is None:
            txt_dim = int(getattr(self.txt_enc.config, "hidden_size", 768))
        if freeze_text:
            for p in self.txt_enc.parameters(): p.requires_grad = False

        self.img_enc = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if freeze_image:
            for p in self.img_enc.parameters(): p.requires_grad = False
        self.img_enc.fc = nn.Identity()
        if partial_unfreeze_image:  # unfreeze last stage
            for name, p in self.img_enc.named_parameters():
                if name.startswith('layer4') or name.startswith('fc'):
                    p.requires_grad = True

        self.proj_txt = nn.Linear(txt_dim, hidden)
        self.proj_img = nn.Linear(img_dim, hidden)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2*hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, input_ids, attention_mask, images):
        txt_out = self.txt_enc(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(txt_out, 'pooler_output') and txt_out.pooler_output is not None:
            txt_feat = txt_out.pooler_output
        else:
            txt_feat = txt_out.last_hidden_state[:, 0, :]
        img_feat = self.img_enc(images)
        t = self.proj_txt(txt_feat)
        v = self.proj_img(img_feat)
        fused = torch.cat([t, v], dim=-1)
        logits = self.head(fused)
        return logits

        """

# ---------------- Metrics & Calibration ----------------

@torch.no_grad()
def softmax_probs(logits): return F.softmax(logits, dim=-1)

def accuracy(preds, labels):
    return (preds == labels).sum() / float(len(labels) + 1e-8)

def macro_f1(preds, labels, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2*prec*rec / (prec + rec + 1e-8)
        f1s.append(float(f1))
    return float(np.mean(f1s))

def expected_calibration_error(probs, labels, n_bins=15):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    ece, N = 0.0, len(labels)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confidences > lo) & (confidences <= hi)
        if not np.any(mask): continue
        acc_bin  = (predictions[mask] == labels[mask]).mean()
        conf_bin = confidences[mask].mean()
        ece += (np.sum(mask) / N) * abs(acc_bin - conf_bin)
    return float(ece)

def plot_reliability(probs: np.ndarray, labels: np.ndarray, out_path: str, n_bins: int = 15):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, accs, confs = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (confidences > lo) & (confidences <= hi)
        if not np.any(mask): continue
        xs.append((lo + hi) / 2)
        accs.append((predictions[mask] == labels[mask]).mean())
        confs.append(confidences[mask].mean())
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    plt.bar(xs, np.array(accs) - np.array(confs), width=1.0/n_bins, alpha=0.4, label='Gap (acc - conf)')
    plt.plot(xs, accs, label='Accuracy per bin'); plt.plot(xs, confs, label='Confidence per bin')
    plt.xlabel('Confidence'); plt.ylabel('Value'); plt.title('Reliability diagram'); plt.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()

def plot_risk_coverage(probs: np.ndarray, labels: np.ndarray, out_path: str):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float32)
    order = np.argsort(-confidences)
    correct_sorted = correct[order]
    coverages = np.arange(1, len(correct_sorted) + 1) / len(correct_sorted)
    acc_at_cov = np.cumsum(correct_sorted) / np.arange(1, len(correct_sorted) + 1)
    risk = 1.0 - acc_at_cov
    plt.figure(figsize=(5, 5))
    plt.plot(coverages, risk); plt.xlabel('Coverage'); plt.ylabel('Risk (1 - accuracy)')
    plt.title('Risk-Coverage curve'); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()

def plot_confmat(probs: np.ndarray, labels: np.ndarray, out_path: str):
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix'); plt.colorbar()
    tick_marks = np.arange(cm.shape[0]); plt.xticks(tick_marks, tick_marks); plt.yticks(tick_marks, tick_marks)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), ha='center', va='center',
                     color='white' if cm[i, j] > thresh else 'black')
    plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()

# ---------------- Train / Eval ----------------

def collate(batch):
    max_len = max(x["input_ids"].shape[0] for x in batch)
    input_ids, attention_mask, images, labels = [], [], [], []
    for b in batch:
        pad = max_len - b["input_ids"].shape[0]
        if pad > 0:
            input_ids.append(torch.cat([b["input_ids"], torch.zeros(pad, dtype=torch.long)], dim=0))
            attention_mask.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)], dim=0))
        else:
            input_ids.append(b["input_ids"]); attention_mask.append(b["attention_mask"])
        images.append(b["image"]); labels.append(b["label"])
    return {
        "input_ids": torch.stack(input_ids, dim=0),
        "attention_mask": torch.stack(attention_mask, dim=0),
        "images": torch.stack(images, dim=0),
        "labels": torch.stack(labels, dim=0),
    }

def _params_trainable_count(ps):
    return sum(p.numel() for p in ps if getattr(p, "requires_grad", False))

def run_epoch(model, loader, optimizer, device, loss_fn, scheduler=None,
              scaler=None, use_amp=False, log_interval=100, epoch_idx=1):
    model.train()
    total_loss = 0.0
    n_seen = 0
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        images = batch["images"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None and device.type == "cuda":
            with torch.cuda.amp.autocast():
                logits = model(input_ids, attention_mask, images)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
        else:
            logits = model(input_ids, attention_mask, images)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if scheduler is not None: scheduler.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n_seen += bs

        if (step % log_interval == 0) or (step == len(loader)):
            elapsed = max(time.time() - t0, 1e-9)
            ips = n_seen / elapsed
            mem = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            avg_loss = total_loss / n_seen
            print(f"[Train] ep{epoch_idx} {step:>4d}/{len(loader)} "
                  f"avg_loss={avg_loss:.4f} curr_loss={loss.item():.4f} "
                  f"speed={ips:.1f} samples/s gpu_mem={mem:.2f}GB", flush=True)

    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device, num_classes, use_amp=False, log_interval=200):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    t0 = time.time()
    n_seen = 0
    for step, batch in enumerate(loader, 1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        images = batch["images"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        if use_amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                logits = model(input_ids, attention_mask, images)
        else:
            logits = model(input_ids, attention_mask, images)

        probs = softmax_probs(logits).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs)

        n_seen += labels.size(0)
        if (step % log_interval == 0) or (step == len(loader)):
            elapsed = max(time.time() - t0, 1e-9)
            ips = n_seen / elapsed
            print(f"[Eval ] {step:>4d}/{len(loader)} speed={ips:.1f} samples/s", flush=True)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)

    acc = float(accuracy(all_preds, all_labels))
    mf1 = float(macro_f1(all_preds, all_labels, num_classes))
    ece = expected_calibration_error(all_probs, all_labels, n_bins=15)
    return {"acc": acc, "macro_f1": mf1, "ece": ece}, all_probs, all_labels

# ---------------- Main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tsv", type=str, required=True)
    parser.add_argument("--val_tsv", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--label_space", type=int, default=6, choices=[2,3,6])
    parser.add_argument("--max_train", type=int, default=2000)
    parser.add_argument("--max_val", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument('--skip_calibration', type=int, choices=[0,1], default=0,
                    help='If 1, do not fit T; just apply fixed_temperature (or T=1.0).')
    parser.add_argument('--fixed_temperature', type=float, default=None,
                    help='If provided and skip_calibration=1, apply this T to logits.')
    parser.add_argument("--image_backbone", type=str, default="resnet18",
                    choices=["resnet18", "resnet50"],
                    help="Image encoder backbone")
    parser.add_argument(
    "--ignore_optimizer_on_resume",
    type=int,
    default=0,
    help="If 1, skip loading optimizer state when resuming (useful for eval-only / epochs=0)."
)




    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_text", type=float, default=None)
    parser.add_argument("--lr_img", type=float, default=None)
    parser.add_argument("--lr_head", type=float, default=None)

    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "linear_warmup"])
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    parser.add_argument("--freeze_text", type=int, choices=[0, 1], default=1)
    parser.add_argument("--freeze_image", type=int, choices=[0, 1], default=1)
    parser.add_argument("--unfreeze_image_last_block", type=int, choices=[0,1], default=0)

    parser.add_argument("--text_model", type=str, default="bert-base-uncased")
    parser.add_argument("--class_weights", type=float, nargs='*', default=None)
    parser.add_argument("--weighted_sampling", type=int, choices=[0,1], default=0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="./smoke_outputs")
    parser.add_argument("--ckpt_dir", type=str, default="./runs/ckpts")
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--early_stop", type=int, default=1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--best_metric", type=str, default="macro_f1", choices=["macro_f1","acc"])
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--amp", type=int, choices=[0,1], default=1)
    parser.add_argument("--log_interval", type=int, default=100)

    args = parser.parse_args()
    args.freeze_text  = bool(args.freeze_text)
    args.freeze_image = bool(args.freeze_image)
    args.early_stop   = bool(args.early_stop)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.text_model, use_fast=True, local_files_only=bool(int(os.getenv('HF_HUB_OFFLINE','0'))))

    train_ds = FakedditTinyDataset(args.train_tsv, args.image_root, label_space=args.label_space,
                                   max_rows=args.max_train, tokenizer=tokenizer, max_len=args.max_len)
    val_ds = FakedditTinyDataset(args.val_tsv, args.image_root, label_space=args.label_space,
                                 max_rows=args.max_val, tokenizer=tokenizer, max_len=args.max_len)

    num_classes = int(args.label_space)

    text_encoder = AutoModel.from_pretrained(args.text_model)
    freeze_image_flag = bool(args.freeze_image)
    if bool(args.unfreeze_image_last_block):
        freeze_image_flag = True  # freeze all, then unfreeze last block inside model
    model = TinyMM(num_classes=num_classes,
               freeze_text=args.freeze_text,
               freeze_image=freeze_image_flag,
               partial_unfreeze_image=bool(args.unfreeze_image_last_block),
               txt_enc=text_encoder,
               image_backbone=getattr(args, "image_backbone", "resnet18"),
              ).to(device)

    """
    model = TinyMM(num_classes=num_classes, freeze_text=args.freeze_text, freeze_image=freeze_image_flag,
                   partial_unfreeze_image=bool(args.unfreeze_image_last_block), txt_enc=text_encoder).to(device)
    """

    # Class weights / sampler
    train_labels = np.array([int(train_ds.labels[i]) for i in train_ds.idxs])
    class_counts = np.bincount(train_labels, minlength=num_classes)
    if args.class_weights is not None and len(args.class_weights) == num_classes:
        weights_np = np.array(args.class_weights, dtype=np.float32)
    else:
        classes_arr = np.arange(num_classes)
        weights_np = compute_class_weight(class_weight='balanced', classes=classes_arr, y=train_labels).astype(np.float32)

    use_sampler = bool(args.weighted_sampling)
    class_weights_torch = None if use_sampler else torch.tensor(weights_np, dtype=torch.float32, device=device)

    sampler = None
    if use_sampler:
        inv_freq = 1.0 / (class_counts + 1e-6)
        sample_weights = inv_freq[train_labels].astype(np.float64)
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )

    pin = device.type == 'cuda'
    # Worker seed for reproducibility
    def _seed_worker(worker_id):
        seed = args.seed + worker_id
        np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        worker_init_fn=_seed_worker
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        worker_init_fn=_seed_worker
    )

    # Loss
    loss_fn = nn.CrossEntropyLoss(weight=class_weights_torch)

    # Optimizer with proper param groups (text, head, *image*)
    lr_text = args.lr_text if args.lr_text is not None else 2e-5
    lr_head = args.lr_head if args.lr_head is not None else 1e-3
    lr_img  = args.lr_img  if args.lr_img  is not None else 5e-6
    head_params = list(model.proj_txt.parameters()) + list(model.proj_img.parameters()) + list(model.head.parameters())
    optim_groups = [
        {"params": [p for p in model.txt_enc.parameters() if p.requires_grad], "lr": lr_text},
        {"params": [p for p in head_params if p.requires_grad], "lr": lr_head},
    ]
    img_trainable = [p for p in model.img_enc.parameters() if getattr(p, "requires_grad", False)]
    if len(img_trainable) > 0:
        optim_groups.append({"params": img_trainable, "lr": lr_img})
    optim = torch.optim.AdamW(optim_groups, weight_decay=1e-2)

    # Log trainable parameter counts
    n_txt  = _params_trainable_count(model.txt_enc.parameters())
    n_img  = _params_trainable_count(model.img_enc.parameters())
    n_head = _params_trainable_count(head_params)
    print(f"[Params] trainable: text={n_txt:,} | image={n_img:,} | head={n_head:,}", flush=True)

    # Scheduler
    total_training_steps = len(train_loader) * max(1, args.epochs)
    if args.scheduler == "linear_warmup":
        warmup_steps = int(args.warmup_ratio * total_training_steps)
        scheduler = get_linear_schedule_with_warmup(optim, num_warmup_steps=warmup_steps, num_training_steps=total_training_steps)
        print(f"[Scheduler] linear_warmup with warmup_steps={warmup_steps} total_steps={total_training_steps}")
    else:
        scheduler = None

    # AMP scaler
    use_amp = (device.type == "cuda" and bool(args.amp))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Checkpoint bookkeeping & resume
    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_val = -float('inf'); best_epoch = 0; epochs_no_improve = 0
    start_epoch = 1
    latest_epoch = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        # Only load optimizer if we actually need it for training and the user didn't opt out
        if (not args.ignore_optimizer_on_resume) and args.epochs > 0:
            opt_state = ckpt.get("optimizer", None)
            if opt_state is not None:
                try:
                    optim.load_state_dict(opt_state)
                except Exception as e:
                    print(f"[Resume] Skipping optimizer load due to mismatch: {e}")
        if scheduler is not None and ckpt.get('scheduler') is not None: scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = int(ckpt.get('epoch', 0)) + 1
        best_val = float(ckpt.get('best_so_far', -float('inf')))
        print(f"[Resume] Loaded checkpoint from {args.resume} at epoch {start_epoch-1} | best_val={best_val:.4f}")

    def _state_dict_cpu(m): return {k: v.detach().cpu() for k, v in m.state_dict().items()}
    def _save_checkpoint(path, epoch, model, optimizer, scheduler, best_so_far, args, extra: Optional[dict]=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            'epoch': epoch,
            'model': _state_dict_cpu(model),
            'optimizer': (optimizer.state_dict() if optimizer is not None else None),
            'scheduler': (scheduler.state_dict() if scheduler is not None else None),
            'best_so_far': best_so_far,
            'args': vars(args),
            'extra': extra or {}
        }
        tmp = path + ".tmp"
        try:
            torch.save(state, tmp)
            os.replace(tmp, path)
        except Exception as e:
            minimal = {'epoch': epoch, 'model': _state_dict_cpu(model), 'best_so_far': best_so_far, 'args': vars(args)}
            torch.save(minimal, path + ".min")
            print(f"[WARN] Checkpoint fallback (minimal) written: {path}.min due to: {e}", flush=True)

    def _on_exit(signum=None, frame=None):
        last_ckpt = os.path.join(args.ckpt_dir, 'last.ckpt')
        print(f"\n[SafeExit] Saving last checkpoint to {last_ckpt}", flush=True)
        _save_checkpoint(last_ckpt, max(latest_epoch, 0), model, optim, scheduler, best_val, args)
        try:
            shutil.copy(last_ckpt, os.path.join(args.ckpt_dir, 'last.pt'))
        except Exception as e:
            print(f"[SafeExit] Copy last.pt failed: {e}", flush=True)

    signal.signal(signal.SIGINT, _on_exit)
    signal.signal(signal.SIGTERM, _on_exit)
    atexit.register(_on_exit)

    t0 = time.time()
    hist = {"train_loss": [], "val": []}

    for ep in range(start_epoch, args.epochs + 1):
        latest_epoch = ep
        tr_loss = run_epoch(model, train_loader, optim, device, loss_fn,
                            scheduler=scheduler, scaler=scaler, use_amp=use_amp,
                            log_interval=args.log_interval, epoch_idx=ep)
        metrics, val_logits_probs, val_labels_np = evaluate(model, val_loader, device, num_classes,
                                                            use_amp=use_amp, log_interval=max(1, args.log_interval*2))
        print(f"[Epoch {ep}] train_loss={tr_loss:.4f} | val_acc={metrics['acc']:.4f} | macro_f1={metrics['macro_f1']:.4f} | ECE={metrics['ece']:.4f}", flush=True)
        hist["train_loss"].append(tr_loss); hist["val"].append(metrics)

        # Save "last"
        last_ckpt = os.path.join(args.ckpt_dir, 'last.ckpt')
        _save_checkpoint(last_ckpt, ep, model, optim, scheduler, best_val, args)
        try:
            shutil.copy(last_ckpt, os.path.join(args.ckpt_dir, 'last.pt'))
        except Exception as e:
            print(f"[WARN] Copy last.pt failed: {e}", flush=True)

        # Save numbered epoch
        if args.save_every > 0 and (ep % args.save_every == 0):
            ep_path = os.path.join(args.ckpt_dir, f'epoch-{ep:03d}.ckpt')
            _save_checkpoint(ep_path, ep, model, optim, scheduler, best_val, args)

        # Best checkpoint
        curr_metric = float(metrics['macro_f1'] if args.best_metric == 'macro_f1' else metrics['acc'])
        if (curr_metric - best_val) > args.min_delta:
            best_val = curr_metric; best_epoch = ep
            best_ckpt = os.path.join(args.ckpt_dir, 'best.ckpt')
            _save_checkpoint(best_ckpt, ep, model, optim, scheduler, best_val, args)
            try:
                shutil.copy(best_ckpt, os.path.join(args.ckpt_dir, 'best.pt'))
            except Exception as e:
                print(f"[WARN] Copy best.pt failed: {e}", flush=True)
            epochs_no_improve = 0
            print(f"[Checkpoint] New best {args.best_metric}={best_val:.4f} at epoch {ep} (saved)", flush=True)
        else:
            epochs_no_improve += 1
            if args.early_stop and epochs_no_improve >= args.patience:
                print(f"[EarlyStop] No improvement in {args.patience} epoch(s). Best epoch={best_epoch} {args.best_metric}={best_val:.4f}", flush=True)
                break

    # ---------- Calibration on validation ----------
    with torch.no_grad():
        all_logits_list, all_labels_list = [], []
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            images = batch["images"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if (device.type == "cuda") and bool(args.amp):
                with torch.cuda.amp.autocast():
                    logits = model(input_ids, attention_mask, images)
            else:
                logits = model(input_ids, attention_mask, images)
            all_logits_list.append(logits.detach())
            all_labels_list.append(labels.detach())

    # Tensors for full validation set
    logits_val   = torch.cat(all_logits_list, dim=0)
    labels_val_t = torch.cat(all_labels_list, dim=0)

    # Numpy labels for all downstream metrics (works even when epochs=0)
    val_labels_np = labels_val_t.detach().cpu().numpy()

    # --- Calibration ---
    if args.skip_calibration:
        # Do not fit on this split; apply fixed T (or identity)
        temp_val = 1.0 if args.fixed_temperature is None else float(args.fixed_temperature)
        temp = torch.tensor(temp_val, device=logits_val.device)
        pre_probs  = F.softmax(logits_val, dim=-1).cpu().numpy()
        pre_ece    = expected_calibration_error(pre_probs, val_labels_np, n_bins=15)
        post_probs = torch.softmax(logits_val / temp, dim=-1).cpu().numpy()
        post_ece   = expected_calibration_error(post_probs, val_labels_np, n_bins=15)
        print(f"[Calib] Using fixed temperature T = {temp_val:.3f}", flush=True)
        print(f"[Calibration] temperature={temp_val:.3f} | ECE before={pre_ece:.4f} -> after={post_ece:.4f}", flush=True)
    else:
        # (keep your existing LBFGS fitting block here)
        pre_probs = F.softmax(logits_val, dim=-1).cpu().numpy()
        pre_ece   = expected_calibration_error(pre_probs, val_labels_np, n_bins=15)

        T_param = nn.Parameter(torch.ones((), device=logits_val.device))
        opt = torch.optim.LBFGS([T_param], lr=0.01, max_iter=50)

        def _nll():
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits_val / T_param.clamp_min(1e-3), labels_val_t)
            loss.backward()
            return loss

        opt.step(_nll)
        temp = T_param.detach()
        post_probs = torch.softmax(logits_val / temp, dim=-1).cpu().numpy()
        post_ece   = expected_calibration_error(post_probs, val_labels_np, n_bins=15)

        print(f"[Calib] Learned temperature T = {float(temp.item()):.3f}", flush=True)
        print(f"[Calibration] temperature={float(temp.item()):.3f} | ECE before={pre_ece:.4f} -> after={post_ece:.4f}", flush=True)

    # ---------- Selective prediction ----------
    preds        = post_probs.argmax(axis=1)
    confidences  = post_probs.max(axis=1)

    # Sanity check (works for both training and eval-only paths)
    assert preds.shape[0] == val_labels_np.shape[0] == confidences.shape[0], \
        f"Shape mismatch: preds={preds.shape}, labels={val_labels_np.shape}, confs={confidences.shape}"

    def selective_metrics(preds_np, labels_np, confs_np, tau: float):
        mask = confs_np >= tau
        kept = int(mask.sum())
        coverage = float(kept) / float(confs_np.shape[0])
        if kept == 0:
            return dict(tau=tau, coverage=0.0, acc_kept=float('nan'), kept=0)
        acc_kept = float((preds_np[mask] == labels_np[mask]).mean())
        return dict(tau=tau, coverage=coverage, acc_kept=acc_kept, kept=kept)

    taus = np.linspace(0.50, 0.95, num=10)
    results  = [selective_metrics(preds, val_labels_np, confidences, t) for t in taus]
    best_sel = max(results, key=lambda d: (np.nan_to_num(d['acc_kept'], nan=-1.0), d['coverage']))
    print(f"[Select] best_tau={best_sel['tau']:.3f} | coverage={best_sel['coverage']:.3f} "
        f"| kept={best_sel['kept']} | acc_kept={best_sel['acc_kept']:.3f}", flush=True)
    target_cov = 0.80
    near = min(results, key=lambda d: abs(d['coverage'] - target_cov))
    print(f"[Select] ~{target_cov*100:.0f}% coverage => tau={near['tau']:.3f} | "
        f"coverage={near['coverage']:.3f} | acc_kept={near['acc_kept']:.3f}", flush=True)

    # ----- Save report + plots -----
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    plot_reliability(post_probs, val_labels_np, str(outdir / "reliability.png"))
    plot_risk_coverage(post_probs, val_labels_np, str(outdir / "risk_coverage.png"))
    plot_confmat(post_probs, val_labels_np, str(outdir / "confusion_matrix.png"))


    report = {
        "args": vars(args),
        "history": hist,
        "class_counts": class_counts.tolist(),
        "class_weights": np.asarray(weights_np).round(6).tolist(),
        "calibration": {"temperature": float(temp.item()), "ece_before": pre_ece, "ece_after": post_ece},
    }
    with open(outdir / "smoke_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.ckpt_dir, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    print(f"[Summary] Best epoch={best_epoch} | best_{args.best_metric}={best_val:.4f}")
    print(f"[Paths] best: {os.path.join(args.ckpt_dir,'best.pt')} | last: {os.path.join(args.ckpt_dir,'last.pt')}")
    elapsed = time.time() - t0
    print(f"[Done] Wrote report to {outdir/'smoke_report.json'} | elapsed={elapsed/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
