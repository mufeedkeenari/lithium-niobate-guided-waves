"""Recompute the Berry phases at the fixed-ion and relaxed-ion structures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from gpaw import FermiDirac, GPAW, PW
from gpaw.berryphase import get_polarization_phase

from polarization import ROOT, SHEARS, proper_shear

CRYSTAL = ROOT / "data" / "crystal"
RHOMBOHEDRAL = np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]]) / 3


def primitive_structure():
    conventional = read(CRYSTAL / "2101845.cif")
    cell = RHOMBOHEDRAL @ conventional.cell.array
    unique = []
    for symbol, position in zip(conventional.symbols, (conventional.positions @ np.linalg.inv(cell)) % 1):
        if not any(symbol == known and np.linalg.norm(position - site - np.rint(position - site)) < 1e-6
                   for known, site in unique):
            unique.append((symbol, position))
    if len(unique) != 10:
        raise ValueError("Expected a ten-atom primitive cell.")
    symbols, fractional = zip(*unique)
    return Atoms(symbols, scaled_positions=fractional, cell=cell, pbc=True)


def structure(reference, state, relaxed):
    atoms = reference.copy()
    gradient = np.eye(3)
    gradient[0, 2] = gradient[2, 0] = SHEARS[state] / 2
    atoms.set_cell(reference.cell.array @ gradient.T, scale_atoms=True)
    if relaxed:
        relaxed_atoms = read(CRYSTAL / "relaxed" / f"{state}.xyz")
        if not np.allclose(relaxed_atoms.cell.array, atoms.cell.array, rtol=0, atol=1e-12):
            raise ValueError(f"Relaxed structure {state} has an inconsistent strain tensor.")
        atoms = relaxed_atoms
    return atoms


def calculate(atoms, directory):
    # Use a unique directory for each Berry-phase cache and SCF log.
    directory.mkdir(parents=True)
    calc = GPAW(
        mode=PW(350), xc="PBE", kpts={"size": (2, 2, 2), "gamma": True}, symmetry="off",
        occupations=FermiDirac(0.02), nbands=-4, maxiter=180,
        convergence={"energy": 1e-6, "density": 2e-6, "eigenstates": 1e-8},
        txt=str(directory / "scf.txt"),
    )
    atoms.calc = calc
    forces = atoms.get_forces()
    homo, lumo = calc.get_homo_lumo()
    phase = get_polarization_phase(calc, name=str(directory / "berry.json"))
    return {"reduced_phase": (np.asarray(phase) / (2 * np.pi)).tolist(),
            "sampled_gap_ev": float(lumo - homo),
            "max_force_ev_a": float(np.linalg.norm(forces, axis=1).max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for SCF logs and results")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("The worker count must be positive.")
    args.output.mkdir(parents=True, exist_ok=False)
    reference = primitive_structure()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for protocol in ("fixed", "relaxed"):
            futures = {state: pool.submit(calculate, structure(reference, state, protocol == "relaxed"),
                                          args.output / protocol / state) for state in SHEARS}
            results[protocol] = {state: run.result() for state, run in futures.items()}
    coefficients = {name: proper_shear({state: value["reduced_phase"] for state, value in cases.items()},
                                      reference.cell.array)
                    for name, cases in results.items()}
    (args.output / "electronic-calculations.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "coefficients.json").write_text(
        json.dumps(coefficients, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(coefficients, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
