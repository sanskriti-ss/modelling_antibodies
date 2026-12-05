"""Generate illustrative time courses: python -m glofitamab_model.plot_coupled_timecourses"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .calibrate_bcell_pk import fit, VSS
from .coupled_bcells import BindingRates, Parameters, simulate

OUTPUT = Path(__file__).with_name("coupled_timecourses")


def scenario():
    vc, q, cl = fit()
    shares = np.array([.8, .2])
    return Parameters(
        binding=BindingRates((2.,)*7, (1.,)*7),
        volumes=(vc, *((VSS-vc)*shares)), flow=tuple(q*shares),
        partition=(1., 1.), clearance=cl, cd20=(1e5, 2e5), cd3=8e4,
        normal_supply=(0.,)*3, normal_turnover=0., malignant_growth=.01,
        bridge_half=.01, activation=2., desensitization=.4, recovery=.2,
        kill_capacity=.4, cytokine_yield=(1e-5, 2e-5),
        cytokine_flow=((2., 1.), (1., .5)), cytokine_decay=(1., 2.),
        il6_baseline=1., temperature_baseline=37., temperature_gain=.8,
        tracking=3., relaxation=.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial", action="store_true", help="resolve free-drug transport within the tumor")
    parser.add_argument("--output", type=Path, help="override the output directory")
    args = parser.parse_args()
    output = args.output or (OUTPUT.with_name("spatial_timecourses") if args.spatial else OUTPUT)
    p = scenario()
    days = np.linspace(0, 35, 841)
    counts = ([4e6*p.volumes[0], 2e9, 0], [0, 0, 1e9], [2e9, 1e9, 1e9])
    doses = [(day, 4/24, mg*1e6/197000) for day, mg in [(0, 2.5), (7, 10), (14, 30)]]
    solver = simulate
    blood_volume_l = p.volumes[0]
    if args.spatial:
        from .spatial_bcells import simulate_spatial
        solver = simulate_spatial
        # Explicit observation-volume assumption for whole-blood flow cytometry.
        blood_volume_l = p.volumes[0] / (1 - 0.45)
        counts[0][0] = 4 * blood_volume_l * 1e6
    runs = [solver(p, days, *counts, infusions=doses), solver(p, days, *counts)]
    output.mkdir(exist_ok=True, parents=True)
    if args.spatial:
        for label, run in zip(("step_up", "control"), runs):
            normal = run["normal"][:, 0] / (blood_volume_l * 1e6)
            malignant = run["malignant"][:, 0] / (blood_volume_l * 1e6)
            np.savetxt(output / f"{label}.csv", np.column_stack((
                days, normal, malignant, normal + malignant, run["normal"].sum(axis=1),
                run["tumor_load"], run["total_B"], run["blood_IL6"], run["temperature"])),
                delimiter=",", comments="", header="day,blood_normal_cells_per_uL,blood_malignant_cells_per_uL,blood_total_cells_per_uL,normal_cells,malignant_cells,total_B_cells,blood_IL6_pg_per_mL,temperature_C")
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    plots = {
        "temperature": [("Body temperature (°C)", lambda r: r["temperature"])],
        "b_cell_concentration": [
            ("Blood B cells (cells/µL)", lambda r: (r["normal"][:, 0] + r["malignant"][:, 0])/(blood_volume_l*1e6)),
            ("Total B cells (billions)", lambda r: r["total_B"]/1e9)],
        "tumor_burden": [("Malignant B cells (billions)", lambda r: r["tumor_load"]/1e9)],
        "cytokines": [("Blood IL-6 (pg/mL)", lambda r: r["blood_IL6"]),
                      ("Blood TNF-α above\nbaseline (pg/mL)", lambda r: r["TNF_excess"][:, 0])]
    }
    if args.spatial:
        treated = runs[0]
        x = treated["tumor_x_mm"]
        # Sample the first-infusion endpoint, day 2, and immediately before dose 2.
        profile_rows = []
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
        for day in (4/24, 2., 7.):
            idx = np.flatnonzero(np.isclose(days, day))[0]
            drug = treated["tumor_free_drug"][idx]
            malignant = treated["tumor_malignant"][idx]
            for depth, concentration, cells in zip(x, drug, malignant):
                profile_rows.append((day, depth, concentration, cells))
            label = "4 hours" if day < 1 else f"Day {day:g}"
            axes[0].plot(x, drug, marker="o", label=label)
            axes[1].plot(x, malignant / treated["tumor_malignant"][0],
                         marker="o", label=label)
        for ax, ylabel in zip(axes, ("Free glofitamab (nM)", "Malignant cells / initial cells")):
            ax.set(xlabel="Depth from blood-facing boundary (mm)", ylabel=ylabel)
        axes[0].legend(frameon=False)
        for ext in ("svg", "png"):
            fig.savefig(output / f"tumor_depth.{ext}", dpi=200)
        plt.close(fig)
        np.savetxt(output / "tumor_depth.csv", profile_rows, delimiter=",", comments="",
                   header="day,depth_mm,free_glofitamab_nM,malignant_cells_in_slab")
    for name, panels in plots.items():
        fig, axs = plt.subplots(1, len(panels), figsize=(5.3*len(panels), 3.25),
                                squeeze=False, layout="constrained")
        for ax, (ylabel, get_values) in zip(axs[0], panels):
            for d, _, _ in doses:
                ax.axvline(d, lw=.8, color="#bcc2ca", ls=":", zorder=0)
            for run, label, color, style in zip(runs, ["Step-up", "No glofitamab"],
                                                 ["#0072B2", "#444444"], ["-", "--"]):
                values = get_values(run)
                if not np.isfinite(values).all() or values.min() < -1e-8:
                    raise ValueError(f"Invalid series: {ylabel}")
                ax.plot(days, values, style, color=color, label=label, lw=2)
            ax.set(xlabel="Days from first infusion", ylabel=ylabel, xlim=(-.3, 35),
                   xticks=[0, 7, 14, 21, 28, 35])
            ax.grid(axis="y", alpha=.15)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
        for ext in ("svg", "png"):
            fig.savefig(output/f"{name}.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
