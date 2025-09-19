
# Fakeddit Multimodal Smoke Test (Text + Image, Late Fusion)

This is a **minimal, fast smoke test** to verify your pipeline can:
- read your `multimodal_train.tsv` / `multimodal_validate.tsv`
- load images from `images/`
- tokenize titles (DistilBERT), encode images (ResNet18), fuse, and train for a single epoch
- report accuracy, macro-F1, **calibration** (ECE via temperature scaling), and a simple **abstention** curve

> **Important:** This is not tuned for SOTA; it’s a *sanity check*. Expect modest accuracy that improves once you unfreeze encoders, train longer, or use stronger models (e.g., CLIP-based vision, larger LMs).

---

## 1) Install

Create a fresh environment and install deps:

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/WSL
source .venv/bin/activate

pip install -r requirements.txt
```

> If you're inside WSL, you may prefer using Linux-style paths (`/home/...`). If you run Python from Windows, use the `\\\\wsl$\\Ubuntu\\...` UNC paths (note the doubled backslashes in your shell).

---

## 2) Run (use your paths)

### Windows (PowerShell/CMD)
```bash
python smoke_test_fakeddit.py ^
  --train_tsv "\\\\wsl$\\Ubuntu\\home\\hollo\\datasets\\fakeddit\\multimodal_only_samples\\multimodal_train.tsv" ^
  --val_tsv   "\\\\wsl$\\Ubuntu\\home\\hollo\\datasets\\fakeddit\\multimodal_only_samples\\multimodal_validate.tsv" ^
  --image_root "\\\\wsl$\\Ubuntu\\home\\hollo\\datasets\\fakeddit\\images" ^
  --label_space 6 --max_train 2000 --max_val 1000 --epochs 1 --batch_size 32
```

### WSL / Linux
```bash
python smoke_test_fakeddit.py \
  --train_tsv "/home/hollo/datasets/fakeddit/multimodal_only_samples/multimodal_train.tsv" \
  --val_tsv   "/home/hollo/datasets/fakeddit/multimodal_only_samples/multimodal_validate.tsv" \
  --image_root "/home/hollo/datasets/fakeddit/images" \
  --label_space 6 --max_train 2000 --max_val 1000 --epochs 1 --batch_size 32
```

**Flags**
- `--label_space {2,3,6}`: choose which label granularity to predict (default=6).
- `--max_train / --max_val`: limits the sample count so the run finishes quickly.
- `--epochs`: keep `1` for a smoke test; increase later.
- `--freeze_text / --freeze_image`: by default encoders are frozen for speed. Remove flags to unfreeze and fine-tune.
- `--lr`: learning rate for unfrozen parameters (default `1e-3`).

---

## 3) Outputs

A JSON report is written to `./smoke_outputs/smoke_report.json` containing:
- args you ran with
- per-epoch tiny history (train loss, val metrics)
- class counts & weights used for rebalancing
- **calibration**: temperature and ECE (before/after)
- **abstention**: printed to console for a few thresholds

---

## 4) Troubleshooting

- **Missing image paths**: The script tries several conventions. If some images are missing, they are replaced with a blank tensor and will log a warning.
- **TSV columns**: It auto-detects `clean_title/title/text` and `2_way_label/3_way_label/6_way_label`. If your files differ, open the script and adjust `find_first` or set a symlinked TSV with the expected headers.
- **Paths**: If Python runs inside WSL, prefer Linux-style paths. If on Windows referencing WSL files, use the UNC `\\\\wsl$\\Ubuntu\\...` variant and doubled backslashes in your shell.

---

## 5) What to expect

With frozen encoders, 1 epoch, and a small subset, this is just to **prove end-to-end**:
- **Non-zero accuracy** above random for your label space
- Reasonable ECE after temperature scaling
- Abstention improves accuracy on the kept set as you raise the threshold

Once the smoke test passes, you can scale up:
- unfreeze encoders (`--freeze_text`/`--freeze_image` off)
- train for more epochs
- use stronger backbones (e.g., CLIP ViT, larger LMs), or add engagement features
- add cross-domain calibration and selective abstention policies
