
import os, json, numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from smoke_test_fakeddit import (
    FakedditTinyDataset, TinyMM, AutoModel, AutoTokenizer,
    softmax_probs, expected_calibration_error, collate
)

BEST_DIR = "runs/deb-v3b-full-e12-bs192-imgunfreeze-ws0-seed43"
TEST_TSV = "/home/hollo/datasets/fakeddit/multimodal_only_samples/multimodal_test_public.tsv"
IMG_ROOT = "/home/hollo/datasets/fakeddit/images"
OUTDIR   = os.path.join(BEST_DIR, "eval_test")
os.makedirs(OUTDIR, exist_ok=True)

# Temperature from your eval_best
T = json.load(open(os.path.join(BEST_DIR, "eval_best", "smoke_report.json")))["calibration"]["temperature"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")

ds = FakedditTinyDataset(TEST_TSV, IMG_ROOT, label_space=6, max_rows=None, tokenizer=tokenizer, max_len=64)
loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=14, pin_memory=(device.type=="cuda"), collate_fn=collate)

# Load checkpoint first to get backbone used during training
ckpt = torch.load(os.path.join(BEST_DIR, "best.ckpt"), map_location=device)
bb = ckpt.get("args", {}).get("image_backbone", "resnet18")

# Build model same as training recipe (respecting image backbone)
txt_enc = AutoModel.from_pretrained("microsoft/deberta-v3-base")
model = TinyMM(num_classes=6, freeze_text=False, freeze_image=False,
               partial_unfreeze_image=True, txt_enc=txt_enc,
               image_backbone=bb).to(device)

# Load weights
model.load_state_dict(ckpt["model"])
model.eval()

all_probs, all_preds, all_labels = [], [], []

with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type=="cuda")):
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention = batch["attention_mask"].to(device)
        images    = batch["images"].to(device)
        labels    = batch["labels"].cpu().numpy()
        logits = model(input_ids, attention, images) / float(T)
        probs  = torch.softmax(logits, dim=-1).cpu().numpy()
        preds  = probs.argmax(axis=1)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels)

all_probs  = np.concatenate(all_probs)
all_preds  = np.concatenate(all_preds)
all_labels = np.concatenate(all_labels)

# Overall metrics
acc  = float(accuracy_score(all_labels, all_preds))
mf1  = float(f1_score(all_labels, all_preds, average="macro"))
ece  = float(expected_calibration_error(all_probs, all_labels, n_bins=15))

json.dump({"accuracy": acc, "macro_f1": mf1, "ece": ece, "temperature": float(T)},
          open(os.path.join(OUTDIR, "overall_metrics.json"), "w"), indent=2)

# Per-class report
report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
import csv
with open(os.path.join(OUTDIR, "per_class_metrics.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class_id","precision","recall","f1","support"])
    for c in range(6):
        r = report[str(c)]
        w.writerow([c, f'{r["precision"]:.4f}', f'{r["recall"]:.4f}', f'{r["f1-score"]:.4f}', int(r["support"])])

# Predictions CSV
conf = all_probs.max(axis=1)
import pandas as pd
pd.DataFrame({"true": all_labels, "pred": all_preds, "conf": conf}).to_csv(os.path.join(OUTDIR, "preds_test.csv"), index=False)

print(f"[Saved] {OUTDIR}/overall_metrics.json, per_class_metrics.csv, preds_test.csv")

