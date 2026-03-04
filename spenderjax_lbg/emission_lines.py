from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EmissionLine:
    wavelength_aa: float
    label: str
    status: int


def load_emission_lines(path: Path) -> list[EmissionLine]:
    lines: list[EmissionLine] = []
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if (not s) or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        wavelength_nm = float(parts[0])
        label = str(parts[2])
        status = int(parts[3])
        lines.append(EmissionLine(wavelength_aa=wavelength_nm * 10.0, label=label, status=status))
    return lines


def emission_line_mask(
    lambda_rest_aa: np.ndarray,
    lines: list[EmissionLine],
    *,
    half_width_aa: float = 10.0,
    good_only: bool = True,
) -> np.ndarray:
    mask = np.zeros_like(lambda_rest_aa, dtype=bool)
    for line in lines:
        if good_only and line.status != 0:
            continue
        mask |= (lambda_rest_aa >= (line.wavelength_aa - half_width_aa)) & (lambda_rest_aa <= (line.wavelength_aa + half_width_aa))
    return mask

