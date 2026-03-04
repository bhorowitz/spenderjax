#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax.training import train_state

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class WindowCnn(nn.Module):
    hidden_dim: int = 128
    conv_widths: tuple[int, ...] = (32, 64, 96)
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x: jnp.ndarray, *, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        h = x
        kernels = (9, 7, 5)
        for width, kernel in zip(self.conv_widths, kernels):
            h = nn.Conv(features=width, kernel_size=(kernel,), padding="SAME")(h)
            h = nn.gelu(h)
            h = nn.max_pool(h, window_shape=(2,), strides=(2,), padding="SAME")
            h = nn.Dropout(rate=float(self.dropout_rate))(h, deterministic=(not train))

        h = jnp.mean(h, axis=1)
        h = nn.Dense(self.hidden_dim)(h)
        h = nn.gelu(h)
        h = nn.Dropout(rate=float(self.dropout_rate))(h, deterministic=(not train))
        h = nn.Dense(12)(h)
        h = nn.gelu(h)
        h = nn.Dropout(rate=float(self.dropout_rate))(h, deterministic=(not train))

        cls_logit = nn.Dense(1)(h).squeeze(-1)
        off_pred = nn.Dense(1)(h).squeeze(-1)
        nhi_pred = nn.Dense(1)(h).squeeze(-1)
        return cls_logit, off_pred, nhi_pred


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 10
    val_frac: float = 0.2
    seed: int = 0
    dropout_rate: float = 0.1
    lambda_offset: float = 0.5
    lambda_lognhi: float = 0.5
    huber_delta_offset: float = 5.0
    huber_delta_lognhi: float = 0.2


def _resolve_injections_npz(dataset_npz: Path, requested: Path | None) -> Path | None:
    if requested is not None:
        path = Path(requested)
        return path if path.exists() else None
    summary_path = dataset_npz.parent / "window_dataset_summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        inj = summary.get("config", {}).get("injections_npz")
        if not inj:
            return None
        path = Path(inj)
        candidates = [path]
        if not path.is_absolute():
            candidates.append((Path.cwd() / path).resolve())
            candidates.append((summary_path.parent / path).resolve())
        for cand in candidates:
            if cand.exists():
                return cand
        return None
    except Exception:
        return None


def _pick_high_purity_threshold(pr_table: list[dict]) -> float:
    if not pr_table:
        return 0.5
    candidates = [row for row in pr_table if float(row.get("precision", 0.0)) >= 0.9]
    if not candidates:
        return 0.5
    best = max(candidates, key=lambda row: float(row.get("recall", 0.0)))
    return float(best["threshold"])


def _make_state(model: WindowCnn, cfg: TrainConfig, x_shape: tuple[int, int, int]) -> train_state.TrainState:
    key = jax.random.PRNGKey(int(cfg.seed))
    dummy = jnp.zeros((1, x_shape[1], x_shape[2]), dtype=jnp.float32)
    params = model.init(key, dummy, train=False)["params"]
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(cfg.learning_rate, weight_decay=float(cfg.weight_decay)))
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def _compute_metrics_np(
    prob: np.ndarray,
    y_cls: np.ndarray,
) -> dict[str, float]:
    pred = prob >= 0.5
    true = y_cls > 0
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & (~true)))
    fn = int(np.sum((~pred) & true))
    tn = int(np.sum((~pred) & (~true)))
    eps = 1e-8
    precision = float(tp / (tp + fp + eps))
    recall = float(tp / (tp + fn + eps))
    acc = float((tp + tn) / max(tp + tn + fp + fn, 1))
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": precision,
        "recall": recall,
        "accuracy": acc,
    }


def _stratified_split(y_cls: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    pos = np.where(y_cls > 0)[0]
    neg = np.where(y_cls == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos_val = int(round(float(val_frac) * len(pos)))
    n_neg_val = int(round(float(val_frac) * len(neg)))
    val_idx = np.concatenate([pos[:n_pos_val], neg[:n_neg_val]])
    train_idx = np.concatenate([pos[n_pos_val:], neg[n_neg_val:]])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx.astype(np.int32), val_idx.astype(np.int32)


def _plot_history(path: Path, history: list[dict]) -> None:
    epochs = np.asarray([h["epoch"] for h in history], dtype=np.int32)
    train_loss = np.asarray([h["train_loss"] for h in history], dtype=np.float32)
    val_loss = np.asarray([h["val_loss"] for h in history], dtype=np.float32)
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.5))
    ax.plot(epochs, train_loss, marker="o", lw=1.2, label="train")
    ax.plot(epochs, val_loss, marker="o", lw=1.2, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Window classifier training history")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_score_hist(path: Path, prob: np.ndarray, y_cls: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.5))
    pos = prob[y_cls > 0]
    neg = prob[y_cls == 0]
    ax.hist(neg, bins=50, alpha=0.65, label=f"neg (N={len(neg)})", color="#377eb8", density=True)
    ax.hist(pos, bins=50, alpha=0.65, label=f"pos (N={len(pos)})", color="#d95f02", density=True)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.set_title("Validation score distributions")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_pr_curve(path: Path, prob: np.ndarray, y_cls: np.ndarray) -> None:
    thresholds = np.linspace(0.0, 1.0, 201, dtype=np.float32)
    precision = []
    recall = []
    true = y_cls > 0
    eps = 1e-8
    for thr in thresholds:
        pred = prob >= float(thr)
        tp = np.sum(pred & true)
        fp = np.sum(pred & (~true))
        fn = np.sum((~pred) & true)
        precision.append(float(tp / (tp + fp + eps)))
        recall.append(float(tp / (tp + fn + eps)))

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 5.0))
    ax.plot(recall, precision, color="#1b9e77", lw=1.5)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Validation precision-recall curve")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_regression_scatter(path: Path, y_true: np.ndarray, y_pred: np.ndarray, label: str) -> None:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 5.6))
    if np.any(finite):
        ax.scatter(y_true[finite], y_pred[finite], s=8, alpha=0.5, color="#377eb8")
        lo = float(min(np.nanmin(y_true[finite]), np.nanmin(y_pred[finite])))
        hi = float(max(np.nanmax(y_true[finite]), np.nanmax(y_pred[finite])))
        ax.plot([lo, hi], [lo, hi], color="0.3", ls="--", lw=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_xlabel(f"True {label}")
    ax.set_ylabel(f"Predicted {label}")
    ax.set_title(f"Validation {label} regression")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_validation_latis_style_examples(
    *,
    outdir: Path,
    dataset_npz: Path,
    data: np.lib.npyio.NpzFile,
    val_rows: np.ndarray,
    val_prob: np.ndarray,
    val_off_pred: np.ndarray,
    val_nhi_pred: np.ndarray,
    threshold: float,
    b_kms: float,
    n_plots: int,
    seed: int,
    injections_npz: Path | None,
) -> dict:
    if int(n_plots) <= 0:
        return {"status": "disabled", "n_requested": int(n_plots), "n_plotted": 0}
    if val_rows.size == 0:
        return {"status": "empty_validation", "n_requested": int(n_plots), "n_plotted": 0}
    required_meta = {"meta_spec", "meta_center_idx"}
    if not required_meta.issubset(set(data.files)):
        return {
            "status": "missing_meta",
            "n_requested": int(n_plots),
            "n_plotted": 0,
            "missing_keys": sorted(list(required_meta - set(data.files))),
        }

    inj_path = _resolve_injections_npz(dataset_npz, injections_npz)
    if inj_path is None:
        return {"status": "missing_injections_npz", "n_requested": int(n_plots), "n_plotted": 0}

    try:
        from recovery.apply_window_classifier_latis import _plot_one_candidate
    except Exception as exc:
        return {
            "status": "plot_import_failed",
            "n_requested": int(n_plots),
            "n_plotted": 0,
            "error": str(exc),
        }

    inj = np.load(inj_path, allow_pickle=True)
    required_inj = {"lambda_rest_aa", "flux_noisy", "err", "continuum", "weight", "z_src", "source_name"}
    if not required_inj.issubset(set(inj.files)):
        return {
            "status": "missing_injection_arrays",
            "n_requested": int(n_plots),
            "n_plotted": 0,
            "missing_keys": sorted(list(required_inj - set(inj.files))),
            "injections_npz": str(inj_path),
        }

    lam = np.asarray(inj["lambda_rest_aa"], dtype=np.float32)
    flux = np.asarray(inj["flux_noisy"], dtype=np.float32)
    err = np.asarray(inj["err"], dtype=np.float32)
    cont = np.asarray(inj["continuum"], dtype=np.float32)
    weight = np.asarray(inj["weight"], dtype=np.float32)
    z_src = np.asarray(inj["z_src"], dtype=np.float32)
    names = np.asarray(inj["source_name"], dtype=object)
    center_true_arr = np.asarray(inj["center_rest_aa"], dtype=np.float32) if "center_rest_aa" in inj.files else None
    has_dla_arr = np.asarray(inj["has_dla"], dtype=np.int8) > 0 if "has_dla" in inj.files else None

    meta_spec = np.asarray(data["meta_spec"], dtype=np.int32)
    meta_center = np.asarray(data["meta_center_idx"], dtype=np.int32)
    n_lam = int(lam.shape[0])
    pix = np.arange(n_lam, dtype=np.float32)

    rng = np.random.default_rng(int(seed))
    plot_dir = outdir / "validation_latis_style_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    order = rng.permutation(int(len(val_rows)))
    chosen: list[int] = []
    seen_specs: set[int] = set()
    for k in order.tolist():
        row = int(val_rows[k])
        if row < 0 or row >= len(meta_spec):
            continue
        si = int(meta_spec[row])
        ci = int(meta_center[row])
        if si < 0 or si >= int(flux.shape[0]) or ci < 0 or ci >= n_lam:
            continue
        if not (np.isfinite(val_prob[k]) and np.isfinite(val_off_pred[k]) and np.isfinite(val_nhi_pred[k])):
            continue
        if si in seen_specs:
            continue
        seen_specs.add(si)
        chosen.append(int(k))
        if len(chosen) >= int(n_plots):
            break

    n_done = 0
    for rank, k in enumerate(chosen, start=1):
        row = int(val_rows[k])
        si = int(meta_spec[row])
        ci = int(meta_center[row])
        center_idx = float(np.clip(float(ci) + float(val_off_pred[k]), 0.0, float(n_lam - 1)))
        center_rest = float(np.interp(center_idx, pix, lam))
        lognhi_pred = float(np.clip(float(val_nhi_pred[k]), 18.0, 23.0))
        name = str(names[si])
        out_path = plot_dir / f"val_{rank:03d}_{name}_spec{si}_p{float(val_prob[k]):.3f}.png"
        _plot_one_candidate(
            out_path,
            name=name,
            z_src=float(z_src[si]),
            lambda_rest=lam,
            flux=flux[si],
            err=err[si],
            continuum=cont[si],
            spender_continuum=None,
            weight=weight[si],
            center_pred=center_rest,
            center_true=(
                float(center_true_arr[si])
                if (center_true_arr is not None and has_dla_arr is not None and bool(has_dla_arr[si]) and np.isfinite(center_true_arr[si]))
                else None
            ),
            lognhi_pred=lognhi_pred,
            prob=float(val_prob[k]),
            threshold=float(threshold),
            b_kms=float(b_kms),
        )
        n_done += 1

    return {
        "status": "ok",
        "n_requested": int(n_plots),
        "n_plotted": int(n_done),
        "plot_dir": str(plot_dir),
        "injections_npz": str(inj_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a first JAX 1D-CNN on windowed synthetic DLA data.")
    parser.add_argument("--dataset-npz", type=Path, default=Path("recovery/plots/window_classifier/window_dataset.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("recovery/plots/window_classifier"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--lambda-offset", type=float, default=1.0)
    parser.add_argument("--lambda-lognhi", type=float, default=0.5)
    parser.add_argument("--huber-delta-offset", type=float, default=3.0)
    parser.add_argument("--huber-delta-lognhi", type=float, default=0.2)
    parser.add_argument("--injections-npz", type=Path, default=None)
    parser.add_argument("--plot-validation-n", type=int, default=100)
    parser.add_argument("--plot-validation-seed", type=int, default=123)
    parser.add_argument("--plot-b-kms", type=float, default=30.0)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not Path(args.dataset_npz).exists():
        raise FileNotFoundError(f"Missing window dataset: {args.dataset_npz}")

    data = np.load(args.dataset_npz, allow_pickle=True)
    x = np.asarray(data["x"], dtype=np.float32)
    y_cls = np.asarray(data["y_cls"], dtype=np.float32)
    y_cls_target = np.asarray(data["y_cls_soft"], dtype=np.float32) if "y_cls_soft" in data.files else y_cls.astype(np.float32)
    y_offset = np.asarray(data["y_offset_pix"], dtype=np.float32)
    y_lognhi = np.asarray(data["y_lognhi"], dtype=np.float32)
    y_mask = np.asarray(data["y_reg_mask"], dtype=np.float32)

    cfg = TrainConfig(
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        val_frac=float(args.val_frac),
        seed=int(args.seed),
        dropout_rate=float(args.dropout_rate),
        lambda_offset=float(args.lambda_offset),
        lambda_lognhi=float(args.lambda_lognhi),
        huber_delta_offset=float(args.huber_delta_offset),
        huber_delta_lognhi=float(args.huber_delta_lognhi),
    )

    train_idx, val_idx = _stratified_split((y_cls > 0).astype(np.int8), val_frac=cfg.val_frac, seed=cfg.seed)

    # Normalize regression targets on the training positives for better optimization conditioning.
    train_pos = train_idx[y_mask[train_idx] > 0]
    if len(train_pos) == 0:
        raise RuntimeError("No positive regression windows in training split.")
    off_mean = float(np.nanmean(y_offset[train_pos]))
    off_std = float(np.nanstd(y_offset[train_pos]))
    nhi_mean = float(np.nanmean(y_lognhi[train_pos]))
    nhi_std = float(np.nanstd(y_lognhi[train_pos]))
    off_std = off_std if np.isfinite(off_std) and off_std > 1e-6 else 1.0
    nhi_std = nhi_std if np.isfinite(nhi_std) and nhi_std > 1e-6 else 1.0

    y_offset_scaled = ((y_offset - off_mean) / off_std).astype(np.float32)
    y_lognhi_scaled = np.full_like(y_lognhi, np.nan, dtype=np.float32)
    finite_nhi = np.isfinite(y_lognhi)
    y_lognhi_scaled[finite_nhi] = ((y_lognhi[finite_nhi] - nhi_mean) / nhi_std).astype(np.float32)

    model = WindowCnn(dropout_rate=float(cfg.dropout_rate))
    state = _make_state(model, cfg, x.shape)

    @jax.jit
    def _train_step(
        state: train_state.TrainState,
        xb: jnp.ndarray,
        yb_cls_target: jnp.ndarray,
        yb_offset: jnp.ndarray,
        yb_lognhi: jnp.ndarray,
        yb_mask: jnp.ndarray,
        dropout_key: jnp.ndarray,
    ):
        def _loss_fn(params):
            logit, off, nhi = state.apply_fn({"params": params}, xb, train=True, rngs={"dropout": dropout_key})
            bce = optax.sigmoid_binary_cross_entropy(logit, yb_cls_target)
            loss_cls = jnp.mean(bce)

            l_off = optax.huber_loss(off - yb_offset, delta=cfg.huber_delta_offset)
            l_nhi = optax.huber_loss(nhi - yb_lognhi, delta=cfg.huber_delta_lognhi)
            denom = jnp.maximum(jnp.sum(yb_mask), 1.0)
            loss_off = jnp.sum(l_off * yb_mask) / denom
            loss_nhi = jnp.sum(l_nhi * yb_mask) / denom

            loss = loss_cls + cfg.lambda_offset * loss_off + cfg.lambda_lognhi * loss_nhi
            return loss, (loss_cls, loss_off, loss_nhi)

        (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss, aux

    @jax.jit
    def _eval_step(
        params,
        xb: jnp.ndarray,
        yb_cls_target: jnp.ndarray,
        yb_offset: jnp.ndarray,
        yb_lognhi: jnp.ndarray,
        yb_mask: jnp.ndarray,
    ):
        logit, off, nhi = model.apply({"params": params}, xb, train=False)
        bce = optax.sigmoid_binary_cross_entropy(logit, yb_cls_target)
        loss_cls = jnp.mean(bce)
        l_off = optax.huber_loss(off - yb_offset, delta=cfg.huber_delta_offset)
        l_nhi = optax.huber_loss(nhi - yb_lognhi, delta=cfg.huber_delta_lognhi)
        denom = jnp.maximum(jnp.sum(yb_mask), 1.0)
        loss_off = jnp.sum(l_off * yb_mask) / denom
        loss_nhi = jnp.sum(l_nhi * yb_mask) / denom
        loss = loss_cls + cfg.lambda_offset * loss_off + cfg.lambda_lognhi * loss_nhi
        prob = jax.nn.sigmoid(logit)
        return loss, prob, off, nhi

    def _iter_batches(indices: np.ndarray, batch_size: int, *, shuffle: bool, seed: int):
        idx = np.asarray(indices, dtype=np.int32).copy()
        if shuffle:
            rng = np.random.default_rng(int(seed))
            rng.shuffle(idx)
        n_full = (len(idx) // int(batch_size)) * int(batch_size)
        for i in range(0, n_full, int(batch_size)):
            yield idx[i : i + int(batch_size)]

    def _predict_all(indices: np.ndarray, batch_size: int = 512):
        probs = np.full((len(indices),), np.nan, dtype=np.float32)
        offs = np.full((len(indices),), np.nan, dtype=np.float32)
        nhis = np.full((len(indices),), np.nan, dtype=np.float32)
        losses: list[float] = []
        ptr = 0
        for bidx in _iter_batches(indices, batch_size, shuffle=False, seed=0):
            xb = jnp.asarray(x[bidx], dtype=jnp.float32)
            yb_cls_target = jnp.asarray(y_cls_target[bidx], dtype=jnp.float32)
            yb_off = jnp.asarray(y_offset_scaled[bidx], dtype=jnp.float32)
            yb_nhi = jnp.asarray(np.nan_to_num(y_lognhi_scaled[bidx], nan=0.0), dtype=jnp.float32)
            yb_mask = jnp.asarray(y_mask[bidx], dtype=jnp.float32)
            loss, prob, off_scaled, nhi_scaled = _eval_step(state.params, xb, yb_cls_target, yb_off, yb_nhi, yb_mask)
            losses.append(float(loss))
            n = len(bidx)
            probs[ptr : ptr + n] = np.asarray(prob)
            offs[ptr : ptr + n] = (np.asarray(off_scaled) * off_std + off_mean).astype(np.float32)
            nhis[ptr : ptr + n] = (np.asarray(nhi_scaled) * nhi_std + nhi_mean).astype(np.float32)
            ptr += n
        return float(np.mean(losses)) if losses else float("nan"), probs[:ptr], offs[:ptr], nhis[:ptr]

    history: list[dict] = []
    dropout_key = jax.random.PRNGKey(int(cfg.seed) + 12345)
    for epoch in range(1, cfg.epochs + 1):
        train_losses = []
        for bidx in _iter_batches(train_idx, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch):
            xb = jnp.asarray(x[bidx], dtype=jnp.float32)
            yb_cls_target = jnp.asarray(y_cls_target[bidx], dtype=jnp.float32)
            yb_off = jnp.asarray(y_offset_scaled[bidx], dtype=jnp.float32)
            yb_nhi = jnp.asarray(np.nan_to_num(y_lognhi_scaled[bidx], nan=0.0), dtype=jnp.float32)
            yb_mask = jnp.asarray(y_mask[bidx], dtype=jnp.float32)
            dropout_key, step_key = jax.random.split(dropout_key)
            state, loss, _aux = _train_step(state, xb, yb_cls_target, yb_off, yb_nhi, yb_mask, step_key)
            train_losses.append(float(loss))

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss, val_prob, val_off_pred, val_nhi_pred = _predict_all(val_idx, batch_size=512)
        val_metrics = _compute_metrics_np(val_prob, y_cls[val_idx][: len(val_prob)])
        history.append(
            {
                "epoch": int(epoch),
                "train_loss": train_loss,
                "val_loss": float(val_loss),
                "val_precision": float(val_metrics["precision"]),
                "val_recall": float(val_metrics["recall"]),
                "val_accuracy": float(val_metrics["accuracy"]),
            }
        )
        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"precision={val_metrics['precision']:.3f} recall={val_metrics['recall']:.3f}"
        )

    # Final validation predictions for diagnostics.
    val_loss, val_prob, val_off_pred, val_nhi_pred = _predict_all(val_idx, batch_size=512)
    y_val_cls = y_cls[val_idx][: len(val_prob)]
    y_val_mask = y_mask[val_idx][: len(val_prob)] > 0
    y_val_off = y_offset[val_idx][: len(val_prob)]
    y_val_nhi = y_lognhi[val_idx][: len(val_prob)]
    cls_metrics = _compute_metrics_np(val_prob, y_val_cls)

    # Save artifacts.
    hist_json = outdir / "window_classifier_history.json"
    hist_json.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    ckpt = {
        "params": jax.device_get(state.params),
        "train_config": cfg.__dict__,
        "target_scaling": {
            "offset_mean": off_mean,
            "offset_std": off_std,
            "lognhi_mean": nhi_mean,
            "lognhi_std": nhi_std,
        },
        "input_shape": tuple(x.shape),
    }
    np.save(outdir / "window_classifier_params.npy", ckpt, allow_pickle=True)

    _plot_history(outdir / "window_classifier_history.png", history)
    _plot_score_hist(outdir / "window_classifier_val_score_hist.png", val_prob, y_val_cls)
    _plot_pr_curve(outdir / "window_classifier_val_pr_curve.png", val_prob, y_val_cls)
    _plot_regression_scatter(
        outdir / "window_classifier_val_offset_scatter.png",
        y_true=y_val_off[y_val_mask],
        y_pred=val_off_pred[y_val_mask],
        label="offset [pix]",
    )
    _plot_regression_scatter(
        outdir / "window_classifier_val_lognhi_scatter.png",
        y_true=y_val_nhi[y_val_mask],
        y_pred=val_nhi_pred[y_val_mask],
        label=r"logNHI",
    )

    # Calibration/recovery-style summary.
    thresholds = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    pr_table = []
    true = y_val_cls > 0
    for thr in thresholds:
        pred = val_prob >= float(thr)
        tp = int(np.sum(pred & true))
        fp = int(np.sum(pred & (~true)))
        fn = int(np.sum((~pred) & true))
        precision = float(tp / max(tp + fp, 1))
        recall = float(tp / max(tp + fn, 1))
        pr_table.append({"threshold": float(thr), "precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn})

    val_rows_eval = np.asarray(val_idx[: len(val_prob)], dtype=np.int32)
    plot_threshold = _pick_high_purity_threshold(pr_table)
    val_plot_summary = _plot_validation_latis_style_examples(
        outdir=outdir,
        dataset_npz=Path(args.dataset_npz),
        data=data,
        val_rows=val_rows_eval,
        val_prob=val_prob,
        val_off_pred=val_off_pred,
        val_nhi_pred=val_nhi_pred,
        threshold=float(plot_threshold),
        b_kms=float(args.plot_b_kms),
        n_plots=int(args.plot_validation_n),
        seed=int(args.plot_validation_seed),
        injections_npz=(Path(args.injections_npz) if args.injections_npz is not None else None),
    )

    summary = {
        "config": cfg.__dict__,
        "dataset": {
            "n_total": int(x.shape[0]),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_channels": int(x.shape[2]),
            "window_size": int(x.shape[1]),
            "uses_soft_class_targets": bool("y_cls_soft" in data.files),
            "class_target_percentiles": {
                "p05": float(jnp.nanpercentile(jnp.asarray(y_cls_target), 5.0)),
                "p50": float(jnp.nanpercentile(jnp.asarray(y_cls_target), 50.0)),
                "p95": float(jnp.nanpercentile(jnp.asarray(y_cls_target), 95.0)),
            },
        },
        "final": {
            "val_loss": float(val_loss),
            "classification": cls_metrics,
            "offset_rmse_pos": float(np.sqrt(np.nanmean((val_off_pred[y_val_mask] - y_val_off[y_val_mask]) ** 2))) if np.any(y_val_mask) else float("nan"),
            "lognhi_rmse_pos": float(np.sqrt(np.nanmean((val_nhi_pred[y_val_mask] - y_val_nhi[y_val_mask]) ** 2))) if np.any(y_val_mask) else float("nan"),
        },
        "target_scaling": {
            "offset_mean": off_mean,
            "offset_std": off_std,
            "lognhi_mean": nhi_mean,
            "lognhi_std": nhi_std,
        },
        "precision_recall_table": pr_table,
        "outputs": {
            "history_json": str(hist_json),
            "params_npy": str(outdir / "window_classifier_params.npy"),
            "history_png": str(outdir / "window_classifier_history.png"),
            "score_hist_png": str(outdir / "window_classifier_val_score_hist.png"),
            "pr_curve_png": str(outdir / "window_classifier_val_pr_curve.png"),
            "offset_scatter_png": str(outdir / "window_classifier_val_offset_scatter.png"),
            "lognhi_scatter_png": str(outdir / "window_classifier_val_lognhi_scatter.png"),
            "validation_latis_style_plots": val_plot_summary,
        },
    }
    out_summary = outdir / "window_classifier_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote: {hist_json}")
    print(f"Wrote: {outdir / 'window_classifier_params.npy'}")
    print(f"Wrote: {out_summary}")
    print(f"Wrote: {outdir / 'window_classifier_history.png'}")
    print(f"Wrote: {outdir / 'window_classifier_val_score_hist.png'}")
    print(f"Wrote: {outdir / 'window_classifier_val_pr_curve.png'}")
    print(f"Wrote: {outdir / 'window_classifier_val_offset_scatter.png'}")
    print(f"Wrote: {outdir / 'window_classifier_val_lognhi_scatter.png'}")
    if isinstance(val_plot_summary, dict):
        status = str(val_plot_summary.get("status", "unknown"))
        n_plotted = int(val_plot_summary.get("n_plotted", 0))
        print(f"Validation LATIS-style plots: status={status} n_plotted={n_plotted}")
        if status == "ok":
            print(f"Wrote: {val_plot_summary.get('plot_dir')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
