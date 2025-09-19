#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Temporal splitter for Fakeddit-style TSVs.
- Combines (train, val, test) TSVs
- Parses a timestamp column (Unix s/ms/us/ns or ISO date strings)
- Sorts by time: earliest -> latest
- Slices into train/val/test by fractions
- Deduplicates by an ID column (default: 'id')
- Writes TSVs + manifest.json with class counts for 2/3/6-way labels

Usage (example):
python make_temporal_splits.py \
  --train_tsv /path/multimodal_train.tsv \
  --val_tsv   /path/multimodal_validate.tsv \
  --test_tsv  /path/multimodal_test_public.tsv \
  --outdir    /path/temporal_splits_v2 \
  --timestamp_col created_utc --timestamp_unit s \
  --id_col id \
  --train_frac 0.70 --val_frac 0.15 --test_frac 0.15
"""
import os, json, math, argparse, warnings, csv
from pathlib import Path
from typing import Optional, Tuple, Dict, List
import numpy as np
import pandas as pd

def load_tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path, sep="\t", dtype=str, na_values=["", "NA", "NaN", "nan"],
        keep_default_na=True, low_memory=False, quoting=csv.QUOTE_NONE, on_bad_lines="skip"
    )

def parse_unix_series_as_datetime(s: pd.Series, unit: str) -> pd.Series:
    # handle strings of digits -> numeric
    sn = pd.to_numeric(s, errors="coerce")
    # if unit="auto", guess a unit
    if unit == "auto":
        # Use median of finite values to guess
        med = np.nanmedian(sn.values.astype(float))
        # Rough thresholds
        if med > 1e16:
            u = "ns"
        elif med > 1e13:
            u = "us"  # microseconds
        elif med > 1e11:
            u = "ms"
        else:
            u = "s"
    else:
        u = unit
    # Convert to datetime (UTC)
    return pd.to_datetime(sn, unit=u, utc=True, errors="coerce")

def parse_datetime_column(df: pd.DataFrame, ts_col: str, ts_unit: str) -> Tuple[pd.Series, str]:
    if ts_col not in df.columns:
        raise ValueError(f"Timestamp column '{ts_col}' not found. Available columns: {list(df.columns)[:50]} ...")
    s = df[ts_col]
    # Try numeric-like first (common for created_utc)
    is_digitish = s.str.fullmatch(r"\d+").fillna(False)
    if is_digitish.any():
        dt = parse_unix_series_as_datetime(s, ts_unit)
        if dt.notna().sum() > 0:
            return dt, f"unix_{ts_unit}"
    # Else try general parser (ISO etc.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        dt = pd.to_datetime(s, errors="coerce", utc=True)
    if dt.notna().sum() == 0:
        raise ValueError(f"Could not parse any timestamps from '{ts_col}'. "
                         f"Examples: {s.head(5).tolist()}")
    return dt, "parsed_iso"

def count_labels(df: pd.DataFrame, label_col: str) -> Dict[str, int]:
    if label_col not in df.columns:
        return {}
    # coerce numeric labels, drop missing
    y = pd.to_numeric(df[label_col], errors="coerce")
    y = y[~y.isna()].astype(int)
    vals, cnts = np.unique(y.values, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(vals, cnts)}

def slice_by_fraction(n: int, fracs: Tuple[float, float, float]) -> Tuple[slice, slice, slice]:
    f_train, f_val, f_test = fracs
    if not math.isclose(f_train + f_val + f_test, 1.0, rel_tol=1e-6):
        raise ValueError("Fractions must sum to 1.0")
    n_train = int(round(n * f_train))
    n_val   = int(round(n * f_val))
    # Make sure we use exactly n rows
    n_test  = n - n_train - n_val
    return slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_tsv", type=str, required=True)
    ap.add_argument("--val_tsv",   type=str, required=True)
    ap.add_argument("--test_tsv",  type=str, required=True)
    ap.add_argument("--outdir",    type=str, required=True)
    ap.add_argument("--timestamp_col", type=str, default="created_utc",
                    help="Name of column with timestamps (default: created_utc)")
    ap.add_argument("--timestamp_unit", type=str, default="auto",
                    choices=["auto", "s", "ms", "us", "ns"],
                    help="Unit for Unix timestamps if numeric-like (default: auto). For your data use 's'.")
    ap.add_argument("--id_col", type=str, default="id")
    ap.add_argument("--train_frac", type=float, default=0.70)
    ap.add_argument("--val_frac",   type=float, default=0.15)
    ap.add_argument("--test_frac",  type=float, default=0.15)
    args = ap.parse_args()

    print(f"[Load] train: {args.train_tsv}")
    print(f"[Load] val:   {args.val_tsv}")
    print(f"[Load] test:  {args.test_tsv}")
    d_tr = load_tsv(args.train_tsv); d_tr["__source__"] = "TRAIN"
    d_va = load_tsv(args.val_tsv);   d_va["__source__"] = "VAL"
    d_te = load_tsv(args.test_tsv);  d_te["__source__"] = "TEST"

    # Union columns so we keep everything that appears
    all_cols = list(dict.fromkeys(list(d_tr.columns) + list(d_va.columns) + list(d_te.columns)))
    df = pd.concat([d_tr.reindex(columns=all_cols),
                    d_va.reindex(columns=all_cols),
                    d_te.reindex(columns=all_cols)],
                   ignore_index=True)
    print(f"[Info] Combined rows: {len(df)}")

    # Timestamp parsing
    try:
        ts, ts_mode = parse_datetime_column(df, args.timestamp_col, args.timestamp_unit)
        df["__ts__"] = ts
        n_na = df["__ts__"].isna().sum()
        if n_na > 0:
            warnings.warn(f"{n_na} rows have NaT timestamps (will be placed at the end).")
        # Sort: time asc, then stable on source order
        df["__ord__"] = np.arange(len(df))
        df = df.sort_values(["__ts__", "__ord__"], ascending=[True, True], kind="mergesort")
    except Exception as e:
        warnings.warn(f"Timestamp parse failed ({e}). Falling back to source order: TRAIN -> VAL -> TEST.")
        df["__ord__"] = np.arange(len(df))
        ts_mode = "fallback_source_order"

    # Deduplicate by ID (keep earliest)
    if args.id_col in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=[args.id_col], keep="first").reset_index(drop=True)
        print(f"[Dedup] Using id_col='{args.id_col}' | removed {before - len(df)} duplicates.")
    else:
        warnings.warn(f"id_col '{args.id_col}' not found; skipping dedup.")

    # Slice by fraction
    sl_tr, sl_va, sl_te = slice_by_fraction(len(df), (args.train_frac, args.val_frac, args.test_frac))
    df_tr = df.iloc[sl_tr].copy()
    df_va = df.iloc[sl_va].copy()
    df_te = df.iloc[sl_te].copy()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Write TSVs (drop helper cols)
    drop_cols = ["__source__", "__ord__", "__ts__"]
    def write_tsv(d: pd.DataFrame, path: Path):
        cols = [c for c in d.columns if c not in drop_cols]
        d.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_NONE, columns=cols)

    write_tsv(df_tr, outdir / "temporal_train.tsv")
    write_tsv(df_va, outdir / "temporal_val.tsv")
    write_tsv(df_te, outdir / "temporal_test.tsv")

    # Build manifest with label counts for 2/3/6 (if present)
    def section_counts(d: pd.DataFrame) -> Dict[str, Dict[str, int]]:
        return {
            "2_way_label": count_labels(d, "2_way_label"),
            "3_way_label": count_labels(d, "3_way_label"),
            "6_way_label": count_labels(d, "6_way_label"),
        }
    manifest = {
        "inputs": {
            "train_tsv": args.train_tsv,
            "val_tsv":   args.val_tsv,
            "test_tsv":  args.test_tsv,
        },
        "outdir": str(outdir),
        "fractions": {
            "train_frac": args.train_frac,
            "val_frac":   args.val_frac,
            "test_frac":  args.test_frac,
        },
        "rows": {
            "total": int(len(df)),
            "train": int(len(df_tr)),
            "val":   int(len(df_va)),
            "test":  int(len(df_te)),
        },
        "timestamp": {
            "mode": ts_mode,
            "column": args.timestamp_col,
            "unit": args.timestamp_unit,
            "train_range_utc": [
                df_tr["__ts__"].min().isoformat() if "__ts__" in df_tr and df_tr["__ts__"].notna().any() else None,
                df_tr["__ts__"].max().isoformat() if "__ts__" in df_tr and df_tr["__ts__"].notna().any() else None,
            ],
            "val_range_utc": [
                df_va["__ts__"].min().isoformat() if "__ts__" in df_va and df_va["__ts__"].notna().any() else None,
                df_va["__ts__"].max().isoformat() if "__ts__" in df_va and df_va["__ts__"].notna().any() else None,
            ],
            "test_range_utc": [
                df_te["__ts__"].min().isoformat() if "__ts__" in df_te and df_te["__ts__"].notna().any() else None,
                df_te["__ts__"].max().isoformat() if "__ts__" in df_te and df_te["__ts__"].notna().any() else None,
            ],
        },
        "id_column_used_for_dedup": args.id_col if args.id_col in df.columns else None,
        "label_counts": {
            "overall": section_counts(df),
            "train":   section_counts(df_tr),
            "val":     section_counts(df_va),
            "test":    section_counts(df_te),
        }
    }
    with open(outdir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("[Done] Wrote:\n"
          f"  {outdir/'temporal_train.tsv'}\n  {outdir/'temporal_val.tsv'}\n"
          f"  {outdir/'temporal_test.tsv'}\n  {outdir/'manifest.json'}")

if __name__ == "__main__":
    main()
