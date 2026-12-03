"""Generate illustrative time courses: python -m glofitamab_model.plot_coupled_timecourses"""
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
    p = scenario()
    days = np.linspace(0, 35, 841)
    counts = ([4e6*p.volumes[0], 2e9, 0], [0, 0, 1e9], [2e9, 1e9, 1e9])
    doses = [(day, 4/24, mg*1e6/197000) for day, mg in [(0, 2.5), (7, 10), (14, 30)]]
    runs = [simulate(p, days, *counts, infusions=doses), simulate(p, days, *counts)]
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    plots = {
        "temperature": [("Body temperature (°C)", lambda r: r["temperature"])],
        "b_cell_concentration": [
            ("Blood B cells (cells/µL)", lambda r: r["normal"][:, 0]/(p.volumes[0]*1e6)),
            ("Total B cells (billions)", lambda r: r["total_B"]/1e9)],
        "tumor_burden": [("Malignant B cells (billions)", lambda r: r["tumor_load"]/1e9)],
        "cytokines": [("Blood IL-6 (pg/mL)", lambda r: r["blood_IL6"]),
                      ("Blood TNF-α above\nbaseline (pg/mL)", lambda r: r["TNF_excess"][:, 0])]
    }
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
            fig.savefig(OUTPUT/f"{name}.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
