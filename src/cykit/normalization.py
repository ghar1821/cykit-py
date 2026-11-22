"""Bead-based normalization for CyTOF data.

Implements the CATALYST-style algorithm:
- 3-parameter log-logistic (LL.3) bead identification via delta separation score
- Running-median smoothing of bead signal
- Per-event slope correction applied uniformly across all channels
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.ndimage
import scipy.optimize

from .gating import add_gate

__all__ = ["compute_bead_baseline", "norm_beads"]

_BEAD_MASSES: dict[str, list[int]] = {
    "eq6":  [89, 115, 140, 159, 175, 209],
    "dvs":  [140, 151, 153, 165, 175],
    "beta": [139, 141, 159, 169, 175],
}

# Map FCS keyword values (lower-cased) to registry keys
_BEAD_KEYWORD_MAP: dict[str, str] = {
    "eq6": "eq6",
    "eq 6": "eq6",
    "eq four element": "eq6",
    "four element": "eq6",
    "eqfour": "eq6",
    "dvs": "dvs",
    "dvs sciences": "dvs",
    "beta": "beta",
    "beta beads": "beta",
    "betatest": "beta",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_bead_type(
    adata: ad.AnnData,
    bead_type: str | Sequence[int] | None,
) -> list[int]:
    """Return the list of bead masses to use."""
    if isinstance(bead_type, str):
        key = bead_type.lower()
        if key in _BEAD_MASSES:
            return _BEAD_MASSES[key]
        raise ValueError(
            f"Unknown bead_type {bead_type!r}. Known keys: {list(_BEAD_MASSES)}"
        )
    if bead_type is not None:
        return list(bead_type)

    # Auto-detect from FCS TEXT keywords (case-insensitive, strip leading $)
    fcs_kw = {k.lstrip("$").lower(): v for k, v in adata.uns.get("fcs", {}).items()}
    for kw in ("beadstype", "beadtype", "bead_type"):
        val = fcs_kw.get(kw)
        if val:
            mapped = _BEAD_KEYWORD_MAP.get(val.lower().strip())
            if mapped:
                return _BEAD_MASSES[mapped]
            warnings.warn(
                f"FCS bead-type keyword value {val!r} not recognized; "
                "scanning var['mass'] for best match.",
                stacklevel=3,
            )
            break

    # Scan var['mass'] for best-matching registry entry
    if "mass" not in adata.var.columns:
        raise ValueError(
            "Could not auto-detect bead type and adata.var has no 'mass' column. "
            "Pass bead_type='eq6', 'dvs', or 'beta'."
        )
    present = {int(m) for m in adata.var["mass"].dropna()}
    best_key = max(_BEAD_MASSES, key=lambda k: len(present & set(_BEAD_MASSES[k])))
    overlap = len(present & set(_BEAD_MASSES[best_key]))
    if overlap >= 3:
        warnings.warn(
            f"Auto-detected bead type '{best_key}' "
            f"({overlap}/{len(_BEAD_MASSES[best_key])} channels found). "
            "Pass bead_type= explicitly to suppress this warning.",
            stacklevel=3,
        )
        return _BEAD_MASSES[best_key]

    raise ValueError(
        "Could not auto-detect bead type (best match had fewer than 3 channels). "
        "Pass bead_type='eq6', 'dvs', or 'beta', or a list of masses."
    )


def _channel_indices(adata: ad.AnnData, masses: Sequence[int]) -> np.ndarray:
    """Column indices for channels matching the given masses."""
    if "mass" not in adata.var.columns:
        raise ValueError(
            "adata.var does not have a 'mass' column; is this CyTOF data?"
        )
    var_masses = adata.var["mass"].to_numpy()
    idx = []
    for m in masses:
        matches = np.where(var_masses == m)[0]
        if len(matches) == 0:
            warnings.warn(f"No channel with mass {m}, skipping.", stacklevel=4)
        else:
            idx.append(int(matches[0]))
    return np.array(idx, dtype=int)


def _time_index(adata: ad.AnnData) -> int:
    """Column index of the time channel."""
    if "kind" in adata.var.columns:
        matches = np.where(adata.var["kind"].to_numpy() == "time")[0]
        if len(matches):
            return int(matches[0])
    for i, name in enumerate(adata.var_names):
        if "time" in name.lower():
            return i
    raise ValueError(
        "No time channel found. Expected kind='time' in adata.var or 'Time' in var_names."
    )


def _ll3(x: np.ndarray, b: float, e: float, d: float) -> np.ndarray:
    """3-parameter log-logistic: d / (1 + (x/e)^b).  Requires x, e > 0."""
    return d / (1.0 + np.power(x / e, b))


def _try_ll3_fit(thresholds: np.ndarray, yields: np.ndarray) -> float | None:
    """Attempt a single LL.3 fit; return inflection point or None on failure."""
    shift = max(0.0, -float(thresholds.min()) + 1e-6)
    xs = thresholds + shift
    try:
        p0 = [2.0, float(np.median(xs)), float(yields.max())]
        lo = [0.1,  xs.min() * 0.1, 0.0]
        hi = [100.0, xs.max() * 10.0, 1.0 + 1e-6]
        popt, _ = scipy.optimize.curve_fit(
            _ll3, xs, yields, p0=p0, bounds=(lo, hi), maxfev=5000
        )
        return float(popt[1]) - shift
    except (RuntimeError, ValueError):
        return None


def _fit_delta_cutoff(thresholds: np.ndarray, yields: np.ndarray) -> float:
    """Return the delta cutoff separating beads from cells/debris.

    Restricts LL.3 fitting to the *bead-specific yield range* (0.1 %–15 %)
    so the dominant cell-population sigmoid does not capture the inflection
    point.  Falls back through progressively wider ranges.

    Rationale: the yield-vs-delta curve typically has
    1. a large sigmoid where cells drop out (yield 100 % → ~5–10 %),
    2. a small but sharp sigmoid where beads drop out (yield ~5–10 % → ~0 %).
    Fitting to the full range makes LL.3 track the dominant cell sigmoid.
    Restricting to yields ≤ 15 % isolates the bead cluster, whose inflection
    is the cutoff we want.
    """
    # 1. Bead-specific range: fit only where yields are in [0.1%, 15%]
    bead_mask = (yields >= 0.001) & (yields <= 0.15)
    if bead_mask.sum() >= 10:
        cutoff = _try_ll3_fit(thresholds[bead_mask], yields[bead_mask])
        if cutoff is not None:
            return cutoff
        # Fallback: steepest slope in bead range
        t_b, y_b = thresholds[bead_mask], yields[bead_mask]
        dydx = np.diff(y_b) / (np.diff(t_b) + 1e-12)
        return float(t_b[int(np.argmin(dydx))])

    # 2. Upper half of threshold range
    mid = len(thresholds) // 2
    cutoff = _try_ll3_fit(thresholds[mid:], yields[mid:])
    if cutoff is not None:
        return cutoff

    # 3. Full range
    cutoff = _try_ll3_fit(thresholds, yields)
    if cutoff is not None:
        return cutoff

    # 4. Final fallback: steepest slope in upper half
    dydx = np.diff(yields[mid:]) / (np.diff(thresholds[mid:]) + 1e-12)
    return float(thresholds[mid + int(np.argmin(dydx))])


def _identify_beads(
    X_raw: np.ndarray,
    X_asinh: np.ndarray,
    bead_idx: np.ndarray,
    dna_idx: np.ndarray,
    trim: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """CATALYST-style bead identification.

    Returns
    -------
    is_bead : bool ndarray (n_events,)
    bead_doublet : bool ndarray (n_events,)
    bead_dist : float ndarray (n_events,), Mahalanobis distance from bead centroid
    cutoff : float, delta threshold used
    """
    # Delta separation score: min(bead channels) - max(DNA channels)
    delta = X_asinh[:, bead_idx].min(axis=1) - X_asinh[:, dna_idx].max(axis=1)

    # Build yield-vs-delta curve (200 evenly spaced thresholds, 1st–99th percentile)
    lo, hi = np.percentile(delta, 1), np.percentile(delta, 99)
    thresholds = np.linspace(lo, hi, 200)
    n = len(delta)
    yields = np.array([(delta > t).sum() / n for t in thresholds], dtype=float)

    cutoff = _fit_delta_cutoff(thresholds, yields)
    bead_prelim = delta > cutoff

    n_prelim = int(bead_prelim.sum())
    _zeros_bool = np.zeros(n, dtype=bool)
    _zeros_float = np.zeros(n, dtype=float)

    if n_prelim < 10:
        warnings.warn(
            f"Only {n_prelim} preliminary bead events (cutoff={cutoff:.3f}). "
            "Check bead_type / dna_masses settings.",
            stacklevel=4,
        )
        return bead_prelim, _zeros_bool.copy(), _zeros_float.copy(), cutoff

    # Tail trimming on raw counts, per bead channel
    bead_raw = X_raw[bead_prelim][:, bead_idx]
    med = np.median(bead_raw, axis=0)
    mad = np.median(np.abs(bead_raw - med), axis=0)
    mad = np.where(mad == 0, 1e-6, mad)
    outlier = np.any(np.abs(bead_raw - med) > trim * mad, axis=1)
    is_bead = bead_prelim.copy()
    is_bead[np.where(bead_prelim)[0][outlier]] = False

    if not is_bead.any():
        warnings.warn("No bead events survived tail trimming.", stacklevel=4)
        return is_bead, _zeros_bool.copy(), _zeros_float.copy(), cutoff

    # Doublet detection: events where ALL bead channels exceed the per-channel
    # minimum of accepted bead events, but are not themselves accepted beads
    ch_min = X_raw[is_bead][:, bead_idx].min(axis=0)
    bead_doublet = (X_raw[:, bead_idx] > ch_min[None, :]).all(axis=1) & ~is_bead

    # Mahalanobis distance from bead centroid (arcsinh space, bead channels only)
    bead_asinh_ok = X_asinh[is_bead][:, bead_idx]
    mu = bead_asinh_ok.mean(axis=0)
    cov = np.cov(bead_asinh_ok.T)
    cov = np.atleast_2d(cov)
    try:
        VI = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        VI = np.linalg.pinv(cov)
    diff = X_asinh[:, bead_idx] - mu[None, :]
    bead_dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, VI, diff).clip(0))

    return is_bead, bead_doublet, bead_dist, cutoff


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def norm_beads(
    adata: ad.AnnData,
    *,
    layer: str,
    bead_type: str | Sequence[int] | None = None,
    dna_masses: Sequence[int] = (191, 193),
    k: int = 500,
    trim: float = 5.0,
    baseline: np.ndarray | None = None,
    key_added: str = "norm",
    plot: str | os.PathLike | None = None,
    save_beads: str | os.PathLike | None = None,
    inplace: bool = False,
) -> ad.AnnData:
    """Normalize CyTOF data using bead-based normalization (CATALYST algorithm).

    Identifies bead events using a 3-parameter log-logistic (LL.3) model on
    the delta separation score (min bead channels − max DNA channels), smooths
    the bead signal with a running median, and applies a per-event correction
    factor (slope) uniformly to all channels.

    Parameters
    ----------
    adata
        AnnData with CyTOF data. Must have ``var['mass']``.
    layer
        Input layer to normalize (usually ``'raw'``).
    bead_type
        ``'eq6'``, ``'dvs'``, ``'beta'``, a list of integer masses, or
        ``None`` for auto-detection from FCS keywords / ``var['mass']``.
    dna_masses
        Masses of DNA intercalator channels (default: Ir191/193).
    k
        Running-median window in bead events (forced odd).
    trim
        MAD multiplier for tail-trimming of bead events.
    baseline
        Pre-computed per-channel mean raw bead counts, shape
        ``(n_bead_channels,)``. When ``None`` the within-file mean is used.
        Pass :func:`compute_bead_baseline` output for multi-file normalization.
    key_added
        Output layer name (default ``'norm'``).
    plot
        Path for PNG bead-identification overlay plot. ``None`` = skip.
    save_beads
        Path for FCS file containing only the bead events. ``None`` = skip.
    inplace
        Modify ``adata`` in-place (default: return a copy).

    Returns
    -------
    AnnData
        With ``layers[key_added]`` (normalized counts) and new ``obs`` columns:
        ``event_type`` (``'bead'``/``'cell'``), ``bead_doublet`` (bool),
        ``bead_dist`` (Mahalanobis), ``bead_delta`` (delta score).
    """
    if not inplace:
        adata = adata.copy()

    if layer not in adata.layers:
        raise KeyError(f"Layer {layer!r} not found in adata.layers.")

    bead_masses = _resolve_bead_type(adata, bead_type)
    bead_idx = _channel_indices(adata, bead_masses)
    dna_idx = _channel_indices(adata, list(dna_masses))

    if len(bead_idx) == 0:
        raise ValueError("No bead channels found in adata.")
    if len(dna_idx) == 0:
        raise ValueError("No DNA channels found in adata.")

    X_raw = np.asarray(adata.layers[layer], dtype=float)
    X_asinh = np.arcsinh(X_raw / 5.0)

    is_bead, bead_doublet, bead_dist, cutoff = _identify_beads(
        X_raw, X_asinh, bead_idx, dna_idx, trim
    )
    delta = X_asinh[:, bead_idx].min(axis=1) - X_asinh[:, dna_idx].max(axis=1)

    n_beads = int(is_bead.sum())
    if n_beads < 10:
        raise ValueError(
            f"Only {n_beads} bead events survived identification. "
            "Cannot compute reliable normalization. "
            "Check bead_type, dna_masses, and trim parameters."
        )

    # Running median over bead events, per channel
    # shape: (n_bead_channels, n_bead_events)
    k_odd = k if k % 2 == 1 else k + 1
    data_bead = X_raw[is_bead][:, bead_idx].T
    smooth = scipy.ndimage.median_filter(data_bead, size=(1, k_odd), mode="nearest")

    # Baseline: mean raw counts of accepted bead events (per bead channel)
    if baseline is None:
        baseline_arr = X_raw[is_bead][:, bead_idx].mean(axis=0)
    else:
        baseline_arr = np.asarray(baseline, dtype=float)
        if baseline_arr.shape[0] != len(bead_idx):
            raise ValueError(
                f"baseline has {baseline_arr.shape[0]} values but {len(bead_idx)} "
                "bead channels were detected."
            )

    # Per-bead-event slope: OLS through origin
    # slope_j = (smooth_j · baseline) / ||smooth_j||²
    num = (smooth * baseline_arr[:, None]).sum(axis=0)   # (n_bead_events,)
    den = (smooth ** 2).sum(axis=0)                      # (n_bead_events,)
    den = np.where(den == 0, 1e-12, den)
    slopes = num / den

    # R² per bead event
    ss_tot = float(((baseline_arr - baseline_arr.mean()) ** 2).sum())
    if ss_tot == 0:
        r2 = np.zeros(n_beads, dtype=float)
    else:
        r2 = np.array(
            [1.0 - ((smooth[:, j] * slopes[j] - baseline_arr) ** 2).sum() / ss_tot
             for j in range(n_beads)],
            dtype=float,
        )

    # Interpolate slopes from bead times to all event times
    # np.interp requires sorted x, and uses edge values for extrapolation
    t_idx = _time_index(adata)
    bead_times = X_raw[is_bead, t_idx]
    all_times = X_raw[:, t_idx]
    sort_ord = np.argsort(bead_times)
    bead_times_s = bead_times[sort_ord]
    slopes_s = slopes[sort_ord]
    r2_s = r2[sort_ord]

    all_slopes = np.interp(all_times, bead_times_s, slopes_s)

    # Apply normalization uniformly to all channels
    out = X_raw * all_slopes[:, None]
    adata.layers[key_added] = out.astype(adata.layers[layer].dtype)

    # Annotate obs
    adata.obs["event_type"] = pd.Categorical(np.where(is_bead, "bead", "cell"))
    adata.obs["bead_doublet"] = bead_doublet.astype(bool)
    adata.obs["bead_dist"] = bead_dist.astype(float)
    adata.obs["bead_delta"] = delta.astype(float)

    # Register bead gate via existing gating infrastructure
    add_gate(adata, "beads", is_bead)

    # Provenance in uns
    adata.uns.setdefault("cykit", {})["norm_beads"] = {
        "layer": key_added,
        "bead_type": bead_type if isinstance(bead_type, str) else str(bead_masses),
        "bead_channels": list(adata.var_names[bead_idx]),
        "k": k,
        "trim": trim,
        "baseline": baseline_arr.tolist(),
        "cutoff": float(cutoff),
        "n_beads": n_beads,
        "slopes": {
            "time": bead_times_s.tolist(),
            "slope": slopes_s.tolist(),
            "r2": r2_s.tolist(),
        },
    }

    if plot is not None:
        _plot_bead_overlay(adata, X_asinh, is_bead, bead_idx, plot)

    if save_beads is not None:
        from .io import write_fcs
        write_fcs(adata[is_bead].copy(), save_beads)

    return adata


def compute_bead_baseline(
    adatas: Sequence[ad.AnnData],
    *,
    layer: str,
    bead_type: str | Sequence[int] | None = None,
    dna_masses: Sequence[int] = (191, 193),
    k: int = 500,
    trim: float = 5.0,
) -> np.ndarray:
    """Compute a pooled per-channel bead baseline across multiple files.

    Use this before calling :func:`norm_beads` on each file when all files
    should be normalized to the same reference signal.

    Parameters
    ----------
    adatas
        One AnnData per file, each with ``var['mass']``.
    layer
        Input layer name (usually ``'raw'``).
    bead_type, dna_masses, k, trim
        Same as :func:`norm_beads`.

    Returns
    -------
    ndarray of shape ``(n_bead_channels,)`` — mean raw counts per channel,
    pooled across all files.
    """
    pools: list[np.ndarray] = []
    n_bead_ch: int | None = None

    for adata in adatas:
        bead_masses = _resolve_bead_type(adata, bead_type)
        bead_idx = _channel_indices(adata, bead_masses)
        dna_idx = _channel_indices(adata, list(dna_masses))

        if n_bead_ch is None:
            n_bead_ch = len(bead_idx)
        elif len(bead_idx) != n_bead_ch:
            raise ValueError(
                f"File has {len(bead_idx)} bead channels; expected {n_bead_ch}."
            )

        X_raw = np.asarray(adata.layers[layer], dtype=float)
        X_asinh = np.arcsinh(X_raw / 5.0)
        is_bead, _, _, _ = _identify_beads(X_raw, X_asinh, bead_idx, dna_idx, trim)

        if is_bead.any():
            pools.append(X_raw[is_bead][:, bead_idx])

    if not pools:
        raise ValueError("No bead events found across all files.")

    return np.concatenate(pools, axis=0).mean(axis=0)


def _plot_bead_overlay(
    adata: ad.AnnData,
    X_asinh: np.ndarray,
    is_bead: np.ndarray,
    bead_idx: np.ndarray,
    path: str | os.PathLike,
) -> None:
    """Scatter-plot all pairs of bead channels; beads in red, cells in grey."""
    import matplotlib.pyplot as plt
    plt.switch_backend("agg")

    names = list(adata.var_names[bead_idx])
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    if not pairs:
        return

    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4), squeeze=False)
    axes = axes[0]

    for ax, (i, j) in zip(axes, pairs):
        xi = X_asinh[:, bead_idx[i]]
        xj = X_asinh[:, bead_idx[j]]
        ax.scatter(xi[~is_bead], xj[~is_bead], s=0.3, c="grey", alpha=0.2, rasterized=True)
        ax.scatter(xi[is_bead],  xj[is_bead],  s=0.5, c="red",  alpha=0.7, rasterized=True)
        ax.set_xlabel(names[i])
        ax.set_ylabel(names[j])

    fig.suptitle("Bead identification (red = beads)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
