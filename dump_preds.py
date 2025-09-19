# dump_preds.py  — robust, backbone-safe, dataset-introspecting evaluator

import argparse, json, os, inspect
from types import SimpleNamespace
import torch
import numpy as np

# Only import sklearn pieces we need (avoids slow import on some setups)
from sklearn.metrics import f1_score, accuracy_score

# Import your training helpers
import smoke_test_fakeddit as stf


# -------- utilities --------

def infer_backbone_from_state_dict(sd_keys):
    ks = list(sd_keys)
    # ResNet-50 (bottleneck) has conv3/downsample.1 params
    if any(".conv3.weight" in k or ".downsample.1.weight" in k for k in ks):
        return "resnet50"
    return "resnet18"

def _maybe_strip_module(sd):
    """Remove 'module.' prefix if model was DDP-trained."""
    if not sd:
        return sd
    needs = all(k.startswith("module.") for k in sd.keys())
    if needs:
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd

def _ece(probs, y_true, n_bins=10):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if not np.any(mask):
            continue
        acc = (predictions[mask] == y_true[mask]).mean()
        conf = confidences[mask].mean()
        ece += probs[mask].shape[0] * abs(acc - conf)
    return float(ece / probs.shape[0])


# -------- dataset builder (introspects constructor) --------

def build_dataset(tsv_path, img_root, label_space, text_model, max_len, split, transform):
    """
    Creates the dataset instance regardless of which class / arg names your training file uses.
    Tries stf.FakedditDataset, then stf.FakedditTinyDataset.
    """
    # 1) choose class
    DS = getattr(stf, "FakedditDataset", None)
    if DS is None:
        DS = getattr(stf, "FakedditTinyDataset", None)
    if DS is None:
        raise ImportError("Neither FakedditDataset nor FakedditTinyDataset was found in smoke_test_fakeddit.py")

    sig = inspect.signature(DS.__init__)
    params = set(sig.parameters.keys())

    # 2) map label_space -> label column if needed
    label_map = {2: "2_way_label", 3: "3_way_label", 6: "6_way_label"}
    label_col = label_map.get(int(label_space), None)

    # 3) try to pass only the kwargs the class actually accepts
    kw = {}

    # TSV path
    if "tsv_path" in params:
        kw["tsv_path"] = tsv_path
    elif "tsv" in params:
        kw["tsv"] = tsv_path
    elif "train_tsv" in params:
        # some classes reuse the same constructor for train/val/test
        kw["train_tsv"] = tsv_path
    else:
        # if this happens, the class probably expects positional args; we'll fall back later
        pass

    # image root
    if "image_root" in params:
        kw["image_root"] = img_root
    elif "img_root" in params:
        kw["img_root"] = img_root

    # label info
    if "label_col" in params and label_col is not None:
        kw["label_col"] = label_col
    elif "label_column" in params and label_col is not None:
        kw["label_column"] = label_col
    elif "label_key" in params and label_col is not None:
        kw["label_key"] = label_col
    elif "label_space" in params:
        kw["label_space"] = int(label_space)

    # text / tokenizer
    if "text_model" in params:
        kw["text_model"] = text_model
    elif "tokenizer_name" in params:
        kw["tokenizer_name"] = text_model
    elif "tokenizer" in params:
        # Lazily instantiate only if required by the dataset
        from transformers import AutoTokenizer
        kw["tokenizer"] = AutoTokenizer.from_pretrained(text_model, use_fast=True)

    # sequence length
    if "max_len" in params:
        kw["max_len"] = int(max_len)
    elif "max_length" in params:
        kw["max_length"] = int(max_len)
    elif "seq_len" in params:
        kw["seq_len"] = int(max_len)

    # split
    if "split" in params:
        kw["split"] = split

    # image transform
    if "transform" in params:
        kw["transform"] = transform
    elif "img_transform" in params:
        kw["img_transform"] = transform
    elif "image_transform" in params:
        kw["image_transform"] = transform

    # 4) instantiate; if it rejects kwargs, try positional fallback
    try:
        return DS(**kw)
    except TypeError as e:
        # positional fallback for classes that don't accept keywords
        # Try the most common positional ordering:
        #   (tsv_path, image_root, label_col, text_model, max_len, transform)
        # Adjust gracefully if 'label_col' is not used (label_space used instead)
        pos = []
        # tsv_path
        pos.append(tsv_path)
        # image_root
        pos.append(img_root)
        # label (column or space)
        if "label_col" in params or "label_column" in params or "label_key" in params:
            pos.append(label_col)
        elif "label_space" in params:
            pos.append(int(label_space))
        # text model or tokenizer
        if "text_model" in params or "tokenizer_name" in params:
            pos.append(text_model)
        elif "tokenizer" in params:
            from transformers import AutoTokenizer
            pos.append(AutoTokenizer.from_pretrained(text_model, use_fast=True))
        # max_len
        pos.append(int(max_len))
        # transform
        pos.append(transform)
        return DS(*pos)


# -------- model builder --------

def build_model_for_ckpt(args, ckpt):
    sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    sd = _maybe_strip_module(sd)

    bb = args.image_backbone
    if bb is None:
        # prefer checkpoint args if present
        ck_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        bb = ck_args.get("image_backbone", None)
    if bb is None:
        bb = infer_backbone_from_state_dict(sd.keys())

    # Build text encoder compatible with stf.TinyMM
    try:
        from transformers import AutoModel
        text_encoder = AutoModel.from_pretrained(args.text_model)
    except Exception:
        text_encoder = None

    model = stf.TinyMM(
        num_classes=int(args.label_space),
        txt_enc=text_encoder,
        image_backbone=bb,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        # Retry strictly only if no unexpected keys (shape mismatches are handled by correct backbone)
        pass
    return model, bb


# -------- main evaluation --------

def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)

    # transforms from your training file
    tfm = None
    if hasattr(stf, "build_transforms"):
        try:
            tfm = stf.build_transforms(split="val")
        except Exception as e:
            print(f"[Warn] build_transforms failed: {e}")
    if tfm is None:
        try:
            import torchvision.transforms as T
            tfm = T.Compose([
                T.Resize((256, 256)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        except Exception:
            tfm = None

    # dataset & loader
    ds = build_dataset(
        tsv_path=args.tsv,
        img_root=args.img_root,
        label_space=args.label_space,
        text_model=args.text_model,
        max_len=args.max_len,
        split="val",
        transform=tfm,
    )

    def _collate(batch):
        # dataset returns dicts with tensors of fixed shapes (thanks to tokenizer padding/max_len)
        keys = batch[0].keys()
        out = {}
        for k in keys:
            v0 = batch[0][k]
            if torch.is_tensor(v0):
                out[k] = torch.stack([b[k] for b in batch], dim=0)
            else:
                out[k] = [b[k] for b in batch]
        return out

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        pin_memory=True,
        collate_fn=_collate,
    )

    # model
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model, used_backbone = build_model_for_ckpt(args, ckpt)
    model.to(device).eval()

    # temperature
    T = 1.0 if args.fixed_temperature is None else float(args.fixed_temperature)

    # forward
    all_probs, all_labels = [], []
    use_amp = bool(args.amp) and (device == "cuda")
    autocast_dev = "cuda" if device == "cuda" else "cpu"
    with torch.no_grad(), torch.amp.autocast(device_type=autocast_dev, enabled=use_amp):
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].cpu().numpy()

            logits = model(input_ids, attn, img) / T
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels)

    probs = np.concatenate(all_probs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    yhat = probs.argmax(axis=1)

    metrics = {
        "acc": float(accuracy_score(y, yhat)),
        "macro_f1": float(f1_score(y, yhat, average="macro")),
        "ece": _ece(probs, y, n_bins=10),
        "n": int(len(y)),
        "n_classes": int(args.label_space),
        "used_backbone": used_backbone,
        "temperature": float(T),
    }
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("[Saved]", os.path.join(args.outdir, "metrics.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", required=True)
    p.add_argument("--img_root", required=True)
    p.add_argument("--label_space", type=int, choices=[2, 3, 6], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--text_model", required=True)
    p.add_argument("--image_backbone", choices=["resnet18", "resnet50"], default=None)
    p.add_argument("--batch_size", type=int, default=192)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--fixed_temperature", type=float, default=None)
    p.add_argument("--outdir", required=True)
    run(p.parse_args())
