from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.units import UnitsWarning


def _filled_float32(arr) -> np.ndarray:
    if hasattr(arr, "filled"):
        return np.asarray(arr.filled(np.nan), dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)


def _load_name_list(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        names.add(s)
    return names


@dataclass(frozen=True)
class LatisLbgRestFrame:
    names: np.ndarray  # (N,) dtype=str
    z: np.ndarray  # (N,) float32
    lambda_rest_aa: np.ndarray  # (Nlam,) float32
    flux: np.ndarray  # (N, Nlam) float32, normalized
    err: np.ndarray  # (N, Nlam) float32, normalized
    model_mfr: np.ndarray  # (N, Nlam) float32, LATIS continuum fit, normalized
    weight: np.ndarray  # (N, Nlam) float32 in {0,1}
    norm: np.ndarray  # (N,) float32; normalization used (microJy scale factor)


def load_latis_lbg_restframe(
    datadir: Path,
    *,
    qso_exclude_file: Path | None = Path("QSO.txt"),
    rest_grid_min: float = 950.0,
    rest_grid_max: float = 1700.0,
    rest_grid_step: float = 0.5,
    norm_min: float = 1300.0,
    norm_max: float = 1500.0,
    max_spectra: int | None = None,
    seed: int = 0,
) -> LatisLbgRestFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnitsWarning)
        specmeas = Table.read(datadir / "latis_zspec.fits")
        spectra = Table.read(datadir / "latis_spectra.fits")

    specmeas.add_index("name")
    spectra.add_index("name")

    # LBG_main sample definition (per request):
    #   (~isqso) & (~isstar) & (z > 2.0) & (badredux == False)
    lbg_mask = (specmeas["z"] > 2.0) & (~specmeas["isqso"]) & (~specmeas["isstar"]) & (~specmeas["badredux"])
    names = np.asarray(specmeas["name"][lbg_mask]).astype(str)

    # Optionally exclude a custom list of mis-labeled QSOs.
    if qso_exclude_file is not None:
        qso_path = Path(qso_exclude_file)
        if (not qso_path.exists()) and qso_path.name == "QSO.txt":
            alt = qso_path.with_name("QSO")
            if alt.exists():
                qso_path = alt
        if qso_path.exists():
            qso_names = _load_name_list(qso_path)
            if qso_names:
                names = names[np.asarray([n not in qso_names for n in names], dtype=bool)]

    if max_spectra is not None and len(names) > max_spectra:
        rng = np.random.default_rng(seed)
        names = rng.choice(names, size=max_spectra, replace=False)

    z = np.asarray([float(specmeas.loc[n]["z"]) for n in names], dtype=np.float32)

    wave_obs = _filled_float32(spectra[0]["wave"])

    lambda_rest = np.arange(rest_grid_min, rest_grid_max + 1e-6, rest_grid_step, dtype=np.float32)
    wnorm = (lambda_rest > norm_min) & (lambda_rest < norm_max)

    flux = np.full((len(names), len(lambda_rest)), np.nan, dtype=np.float32)
    err = np.full((len(names), len(lambda_rest)), np.nan, dtype=np.float32)
    model_mfr = np.full((len(names), len(lambda_rest)), np.nan, dtype=np.float32)
    norm_arr = np.full((len(names),), np.nan, dtype=np.float32)

    for i, name in enumerate(names):
        flux_obs = _filled_float32(spectra.loc[name]["flux"])
        err_obs = _filled_float32(spectra.loc[name]["error"])
        mfr_obs = _filled_float32(spectra.loc[name]["model_mfr"])
        rest_wave = wave_obs / (1.0 + float(z[i]))

        flux_rest = np.interp(lambda_rest, rest_wave, flux_obs, left=np.nan, right=np.nan).astype(np.float32)
        err_rest = np.interp(lambda_rest, rest_wave, err_obs, left=np.nan, right=np.nan).astype(np.float32)
        mfr_rest = np.interp(lambda_rest, rest_wave, mfr_obs, left=np.nan, right=np.nan).astype(np.float32)

        if not np.any(np.isfinite(flux_rest[wnorm])):
            continue
        norm = np.nanmedian(flux_rest[wnorm])
        if (not np.isfinite(norm)) or norm == 0.0:
            continue

        flux[i] = flux_rest / norm
        err[i] = err_rest / norm
        model_mfr[i] = mfr_rest / norm
        norm_arr[i] = float(norm)

    weight = (np.isfinite(flux) & np.isfinite(err) & (err > 0)).astype(np.float32)

    # Drop spectra with no usable pixels after interpolation/normalization.
    keep = np.sum(weight, axis=1) > 0
    names = names[keep]
    z = z[keep]
    flux = flux[keep]
    err = err[keep]
    model_mfr = model_mfr[keep]
    weight = weight[keep]
    norm_arr = norm_arr[keep]
    return LatisLbgRestFrame(
        names=names,
        z=z,
        lambda_rest_aa=lambda_rest,
        flux=flux,
        err=err,
        model_mfr=model_mfr,
        weight=weight,
        norm=norm_arr,
    )
