"""Extract the proper piezoelectric shear response from reduced Berry phases."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SHEARS = {"zero": 0.0, "minus": -0.008, "plus": 0.008}
E_PER_ANGSTROM_SQUARED = 16.02176634


def proper_shear(phases, reference_cell):
    """Take a branch-aligned centered derivative of Pₓ with respect to γₓz."""
    zero = np.asarray(phases["zero"])
    cell = np.asarray(reference_cell)
    left = np.asarray(phases["minus"]) - zero
    right = np.asarray(phases["plus"]) - zero
    delta = (right - np.rint(right)) - (left - np.rint(left))
    shear_interval = SHEARS["plus"] - SHEARS["minus"]
    return float(E_PER_ANGSTROM_SQUARED * (delta @ cell)[0]
                 / (shear_interval * abs(np.linalg.det(cell))))


def from_phase_records(path=ROOT / "data" / "polarization.json"):
    """Reduce the stored spin-paired GPAW phase strings and ionic terms."""
    records = json.loads(path.read_text(encoding="utf-8"))
    coefficients = {}
    for protocol, states in records.items():
        phases = {}
        for state, record in states.items():
            electronic = np.array([np.mean(strings)
                                   for strings in record["electronic_phase_strings_rad"]]) / np.pi
            ionic = np.asarray(record["paw_valence_charges"]) @ record["fractional_positions"]
            phases[state] = electronic + ionic
        coefficients[protocol] = proper_shear(phases, states["zero"]["cell_angstrom"])
    return coefficients


if __name__ == "__main__":
    print(json.dumps(from_phase_records(), indent=2, allow_nan=False))
