#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        for row in reader:
            rows.append(dict(row))
    return rows


def _to_int(row: dict, key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return int(default)


def _to_float(row: dict, key: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _plot_comparison(
    out_png: Path,
    overlap_rows: list[dict],
    *,
    n_model_pos: int,
    n_spender_pos: int,
    n_overlap: int,
) -> None:
    ranks_model = np.asarray([float(r["rank_model"]) for r in overlap_rows], dtype=np.float32)
    ranks_spender = np.asarray([float(r["rank_spender"]) for r in overlap_rows], dtype=np.float32)
    p_model = np.asarray([float(r["prob_model"]) for r in overlap_rows], dtype=np.float32)
    p_spender = np.asarray([float(r["prob_spender"]) for r in overlap_rows], dtype=np.float32)
    d_rank = np.asarray([float(r["rank_delta_model_minus_spender"]) for r in overlap_rows], dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))

    ax0 = axes[0]
    if ranks_model.size > 0:
        ax0.scatter(ranks_spender, ranks_model, s=12, alpha=0.65, color="#377eb8")
        lo = float(min(np.nanmin(ranks_model), np.nanmin(ranks_spender)))
        hi = float(max(np.nanmax(ranks_model), np.nanmax(ranks_spender)))
        ax0.plot([lo, hi], [lo, hi], color="0.35", ls="--", lw=1.0)
    ax0.set_xlabel("Rank (spender-trained)")
    ax0.set_ylabel("Rank (model_mfr-trained)")
    ax0.set_title("Shared candidates rank comparison")
    ax0.grid(True, alpha=0.2)

    ax1 = axes[1]
    if d_rank.size > 0:
        ax1.hist(d_rank, bins=40, color="#d95f02", alpha=0.85, edgecolor="none")
    ax1.axvline(0.0, color="0.3", ls="--", lw=1.0)
    ax1.set_xlabel("Rank delta (model_mfr - spender)")
    ax1.set_ylabel("Count")
    ax1.set_title("Rank shift distribution")
    ax1.grid(True, alpha=0.2)

    ax2 = axes[2]
    if p_model.size > 0:
        ax2.scatter(p_spender, p_model, s=12, alpha=0.65, color="#1b9e77")
        ax2.plot([0.0, 1.0], [0.0, 1.0], color="0.35", ls="--", lw=1.0)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Probability (spender-trained)")
    ax2.set_ylabel("Probability (model_mfr-trained)")
    ax2.set_title("Shared candidates probability")
    ax2.grid(True, alpha=0.2)

    fig.suptitle(
        f"LATIS candidate overlap: model_mfr={n_model_pos}, spender={n_spender_pos}, overlap={n_overlap}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare LATIS DLA candidate lists between two classifier runs.")
    parser.add_argument(
        "--model-csv",
        type=Path,
        default=Path("recovery/plots/latis_model_mfr_forestbuf/latis_classifier_all_metrics.csv"),
    )
    parser.add_argument(
        "--spender-csv",
        type=Path,
        default=Path("recovery/plots/latis_spender_forestbuf/latis_classifier_all_metrics.csv"),
    )
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots/latis_model_vs_spender_compare"))
    parser.add_argument("--topk", type=int, default=300)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not args.model_csv.exists():
        raise FileNotFoundError(f"Missing model CSV: {args.model_csv}")
    if not args.spender_csv.exists():
        raise FileNotFoundError(f"Missing spender CSV: {args.spender_csv}")

    rows_model = _read_rows(args.model_csv)
    rows_spender = _read_rows(args.spender_csv)
    by_name_model = {str(r.get("name", "")): r for r in rows_model}
    by_name_spender = {str(r.get("name", "")): r for r in rows_spender}

    pos_model = {n for n, r in by_name_model.items() if _to_int(r, "predicted_positive", 0) > 0}
    pos_spender = {n for n, r in by_name_spender.items() if _to_int(r, "predicted_positive", 0) > 0}
    overlap = sorted(pos_model & pos_spender)
    model_only = sorted(pos_model - pos_spender)
    spender_only = sorted(pos_spender - pos_model)

    overlap_rows: list[dict] = []
    for name in overlap:
        rm = by_name_model[name]
        rs = by_name_spender[name]
        rank_model = _to_int(rm, "rank", 0)
        rank_spender = _to_int(rs, "rank", 0)
        prob_model = _to_float(rm, "probability")
        prob_spender = _to_float(rs, "probability")
        overlap_rows.append(
            {
                "name": str(name),
                "rank_model": int(rank_model),
                "rank_spender": int(rank_spender),
                "rank_delta_model_minus_spender": int(rank_model - rank_spender),
                "prob_model": float(prob_model),
                "prob_spender": float(prob_spender),
                "prob_delta_model_minus_spender": float(prob_model - prob_spender),
                "lognhi_model": _to_float(rm, "predicted_lognhi"),
                "lognhi_spender": _to_float(rs, "predicted_lognhi"),
                "center_model": _to_float(rm, "predicted_center_rest_aa"),
                "center_spender": _to_float(rs, "predicted_center_rest_aa"),
                "z_src_model": _to_float(rm, "z_src"),
            }
        )
    overlap_rows.sort(key=lambda r: (0.5 * (r["rank_model"] + r["rank_spender"]), -0.5 * (r["prob_model"] + r["prob_spender"])))

    out_overlap_csv = outdir / "candidate_overlap.csv"
    if overlap_rows:
        fieldnames = list(overlap_rows[0].keys())
    else:
        fieldnames = ["name"]
    with out_overlap_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in overlap_rows:
            writer.writerow(row)

    out_model_only_csv = outdir / "candidate_model_only.csv"
    with out_model_only_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=["name", "rank_model", "prob_model"])
        writer.writeheader()
        for name in model_only:
            r = by_name_model[name]
            writer.writerow(
                {
                    "name": str(name),
                    "rank_model": _to_int(r, "rank", 0),
                    "prob_model": _to_float(r, "probability"),
                }
            )

    out_spender_only_csv = outdir / "candidate_spender_only.csv"
    with out_spender_only_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=["name", "rank_spender", "prob_spender"])
        writer.writeheader()
        for name in spender_only:
            r = by_name_spender[name]
            writer.writerow(
                {
                    "name": str(name),
                    "rank_spender": _to_int(r, "rank", 0),
                    "prob_spender": _to_float(r, "probability"),
                }
            )

    topk = int(max(args.topk, 1))
    top_model = {
        n
        for n, r in by_name_model.items()
        if _to_int(r, "predicted_positive", 0) > 0 and _to_int(r, "rank", 10**9) <= topk
    }
    top_spender = {
        n
        for n, r in by_name_spender.items()
        if _to_int(r, "predicted_positive", 0) > 0 and _to_int(r, "rank", 10**9) <= topk
    }
    n_model_pos = int(len(pos_model))
    n_spender_pos = int(len(pos_spender))
    n_overlap = int(len(overlap))
    jaccard = float(n_overlap / max(len(pos_model | pos_spender), 1))
    topk_overlap = int(len(top_model & top_spender))

    out_png = outdir / "candidate_overlap_comparison.png"
    _plot_comparison(
        out_png,
        overlap_rows,
        n_model_pos=n_model_pos,
        n_spender_pos=n_spender_pos,
        n_overlap=n_overlap,
    )

    out_summary_json = outdir / "candidate_overlap_summary.json"
    summary = {
        "counts": {
            "n_model_predicted_positive": n_model_pos,
            "n_spender_predicted_positive": n_spender_pos,
            "n_overlap": n_overlap,
            "n_model_only": int(len(model_only)),
            "n_spender_only": int(len(spender_only)),
            "jaccard_overlap": jaccard,
        },
        "topk": {
            "k": topk,
            "n_model_in_topk": int(len(top_model)),
            "n_spender_in_topk": int(len(top_spender)),
            "n_overlap_topk": int(topk_overlap),
        },
        "outputs": {
            "overlap_csv": str(out_overlap_csv),
            "model_only_csv": str(out_model_only_csv),
            "spender_only_csv": str(out_spender_only_csv),
            "comparison_png": str(out_png),
        },
    }
    out_summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote: {out_overlap_csv}")
    print(f"Wrote: {out_model_only_csv}")
    print(f"Wrote: {out_spender_only_csv}")
    print(f"Wrote: {out_png}")
    print(f"Wrote: {out_summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
