"""Compare lithium niobate plate modes with measured laser ultrasound spectra."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from measurements import scan_manifest, verify_scan
import plate
from polarization import from_phase_records

MODELS = ("published", "fixed", "relaxed")
THICKNESSES = np.arange(500, 511) / 1000
K_COLUMN = plate.K[:, None]
DISPLAY_SCAN = "ShortShort90Deg2Xdir.mat"


@lru_cache(maxsize=None)
def common_modes(angle):
    """Select modes with appreciable surface-normal motion in the reference models."""
    curves = [plate.real_curves(angle, boundary, "published") for boundary in plate.BOUNDARIES]
    curves.append(plate.real_curves(angle, "SS", "uncoupled"))
    return np.logical_and.reduce([(f > 3.1) & (f < 11.9) & (visibility > 0.13)
                                  for f, visibility in curves])


def shift_thickness(frequencies, thickness):
    ratio = thickness / plate.H
    return np.column_stack([np.interp(plate.K * ratio, plate.K, branch) / ratio
                            for branch in frequencies.T])


def compare_scan(scan, spectrum, band):
    image, dk, df, first_bin = spectrum
    scale = np.percentile(image[:int(np.ceil(16 / dk))], 95)
    common = common_modes(scan.angle)
    train = common & (K_COLUMN > 2.25) & (K_COLUMN <= 8)
    held = common & (K_COLUMN > band[0]) & (K_COLUMN <= band[1]) & (K_COLUMN < 15.75)
    if not np.any(held):
        raise ValueError("The evaluation band has no modes on the shared mask.")
    result, curves = {}, {}
    for name in MODELS:
        nominal, _ = plate.real_curves(scan.angle, scan.boundary, name)
        candidates = []
        for thickness in THICKNESSES:
            fitted = shift_thickness(nominal, thickness)
            support = plate.score(image, fitted, train, (dk, df, first_bin), scale)
            candidates.append((support, float(thickness), fitted))
        _, thickness, prediction = max(candidates, key=lambda row: row[:2])
        result[name] = {"thickness_mm": thickness,
                        "evaluation_support": plate.score(image, prediction, held, (dk, df, first_bin), scale)}
        curves[name] = prediction
    return result, curves, scale


def plot(path, spectrum, curves, scale, output_rows, band, reduction):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    image, dk, df, start = spectrum
    n_k, n_f = image.shape
    extent = (-dk / 2, (n_k - 0.5) * dk, (start - 0.5) * df, (start + n_f - 0.5) * df)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 4.9),
                               gridspec_kw={"width_ratios": [1, 1, 1.22]})
    for ax, model, title in zip(axes, ("fixed", "relaxed"), ("Fixed ions", "Relaxed ions")):
        ax.imshow(np.log1p(image.T / scale), extent=extent, origin="lower",
                  cmap="Greys", vmin=0, vmax=2.3, aspect="auto")
        ax.plot(plate.K, curves[model], color="#c14517" if model == "fixed" else "#00777d",
                linewidth=0.85, alpha=0.84)
        ax.axvspan(*band, color="#587387", alpha=0.12, linewidth=0)
        ax.set(xlim=(2.5, 15.75), ylim=(3.1, 11.9), title=title,
               xlabel="Wavenumber (rad/mm)")
    axes[0].set_ylabel("Frequency (MHz)")
    axes[1].set_yticklabels([])
    labels = ["OO 90°, paint", "OO 90°, UV", "OO 0°, paint", "OO 0°, UV",
              "OS 90°", "OS 0°", "SS 90°", "SS 0°"]
    chart = axes[2]
    for i, (row, label) in enumerate(zip(output_rows, labels)):
        values = [row[model]["evaluation_support"] for model in ("fixed", "relaxed", "published")]
        chart.plot(values[:2], [i, i], color="#a4aeb7", linewidth=1.1, zorder=0)
        for number, color, marker in zip(values, ("#c14517", "#00777d", "#434b58"), ("o", "o", "|")):
            chart.scatter(number, i, color=color, marker=marker, s=33, zorder=2)
    chart.set(title="Support in the evaluation band", yticks=range(len(labels)), yticklabels=labels,
              xlabel="Mean log spectral support")
    chart.invert_yaxis()
    handles = [Line2D([], [], linestyle="none", marker=m, color=c, label=name)
               for m, c, name in [("o", "#c14517", "Fixed ions"), ("o", "#00777d", "Relaxed ions"),
                                  ("|", "#434b58", "Published tensor")]]
    figure.legend(handles=handles, frameon=False, loc="lower center", ncol=3,
                  bbox_to_anchor=(0.52, 0.005))
    figure.suptitle("From atomic shear response to guided waves in lithium niobate",
                    fontsize=15, weight="bold", y=0.98)
    figure.text(0.055, 0.89, f"Measured 90° short/short scan · {reduction} spectra · shaded evaluation band",
                fontsize=10, color="#434b58")
    figure.tight_layout(rect=(0.025, 0.085, 0.995, 0.87))
    figure.savefig(path, dpi=165)
    plt.close(figure)


def run(directory, coefficients, band, reduction, output):
    if set(coefficients) != {"fixed", "relaxed"} or not np.isfinite(list(coefficients.values())).all():
        raise ValueError("Supply one finite fixed-ion and one finite relaxed-ion coefficient.")
    scans = scan_manifest()
    for scan in scans:
        verify_scan(directory / scan.filename, scan)
    plate.configure(coefficients)
    common_modes.cache_clear()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scan in scans:
        spectrum = plate.fft_map(directory / scan.filename, reduction == "wedge")
        result, curves, scale = compare_scan(scan, spectrum, band)
        rows.append({"scan": scan.filename, "angle_deg": scan.angle, "boundary": scan.boundary, **result})
        if scan.filename == DISPLAY_SCAN:
            display = (spectrum, curves, scale)
    report = {
        "shear_coefficient_c_m2": coefficients,
        "relaxed_minus_fixed_c_m2": coefficients["relaxed"] - coefficients["fixed"],
        "calibration_band_rad_mm": [2.25, 8.0], "evaluation_band_rad_mm": band,
        "spectrum_reduction": reduction, "scans": rows,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    with (output / "support.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scan", "angle_deg", "boundary", "model", "thickness_mm", "evaluation_support"])
        for row in rows:
            for model in MODELS:
                result = row[model]
                writer.writerow([row["scan"], row["angle_deg"], row["boundary"], model,
                                 result["thickness_mm"], result["evaluation_support"]])
    plot(output / "guided-waves.png", *display, rows, band, reduction)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("scans"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--coefficients", type=Path, help="Use coefficients from a fresh GPAW calculation")
    parser.add_argument("--reduction", choices=("wedge", "raw"), default="wedge")
    parser.add_argument("--evaluation-band", type=float, nargs=2, default=(8, 15.75),
                        metavar=("MIN_K", "MAX_K"))
    args = parser.parse_args()
    low, high = args.evaluation_band
    if not 8 <= low < high <= 15.75:
        parser.error("Keep the evaluation band between 8.0 and 15.75 rad/mm.")
    try:
        coefficients = (json.loads(args.coefficients.read_text(encoding="utf-8"))
                        if args.coefficients else from_phase_records())
        report = run(args.data_dir, coefficients, args.evaluation_band, args.reduction, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    improvements = [row["relaxed"]["evaluation_support"] - row["fixed"]["evaluation_support"]
                    for row in report["scans"]]
    print(f"Processed {len(improvements)} spectra. Relaxed minus fixed support: "
          f"{min(improvements):.3f} to {max(improvements):.3f}.")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
