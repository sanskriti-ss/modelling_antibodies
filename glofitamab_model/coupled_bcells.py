"""Three-site glofitamab ODE, initialized at the start of glofitamab treatment.

Site order: blood, normal tissue, tumor. Cells are counts, binding species nM,
cytokines excess over baseline in pg/mL, site volumes L, and time days.
Effective kinetic, response and transport parameters require independent calibration.
"""
from dataclasses import dataclass, fields

import numpy as np
from scipy.integrate import solve_ivp

from .bcell_binding import BindingRates, INDEX, POPULATIONS, STATES, binding_rhs

SITES = ("blood", "normal_tissue", "tumor")
LOCAL = (*STATES, "normal", "malignant", "resting", "active", "post",
         "IL6_excess", "TNF_excess", "drug_lost")
I = {name: i for i, name in enumerate(LOCAL)}
MOLECULES_PER_NMOL = 6.02214076e14


@dataclass(frozen=True)
class Parameters:
    binding: BindingRates
    volumes: tuple                  # three site volumes, L
    flow: tuple                     # blood-to-tissue and blood-to-tumor, L/day
    partition: tuple                # tissue:blood free concentration ratios
    clearance: float                # blood, L/day
    cd20: tuple                     # molecules per normal and malignant B cell
    cd3: float                      # molecules per T cell
    normal_supply: tuple            # effective replenishment, cells/day by site
    normal_turnover: float          # /day
    malignant_growth: float         # net untreated growth /day
    bridge_half: float              # local bridge concentration, nM
    activation: float               # resting -> active, /day at saturation
    desensitization: float          # active -> post, /day
    recovery: float                 # post -> resting, /day
    kill_capacity: float            # maximum target kills per active cell per day
    cytokine_yield: tuple           # IL6, TNF: pg per active cell per day
    cytokine_flow: tuple            # IL6, TNF: each has two site flows, L/day
    cytokine_decay: tuple           # IL6, TNF: /day
    il6_baseline: float             # pg/mL
    temperature_baseline: float     # degrees Celsius
    temperature_gain: float         # degrees Celsius per log fold IL6
    tracking: float                 # /day
    relaxation: float               # /day

    def __post_init__(self):
        shapes = dict(volumes=(3,), flow=(2,), partition=(2,), cd20=(2,),
                      normal_supply=(3,), cytokine_yield=(2,), cytokine_flow=(2, 2),
                      cytokine_decay=(2,))
        for field in fields(self):
            if field.name == "binding":
                continue
            v = np.asarray(getattr(self, field.name), dtype=float)
            if v.shape != shapes.get(field.name, ()) or not np.isfinite(v).all() or (v < 0).any():
                raise ValueError(f"Invalid {field.name}")
            if field.name in ("volumes", "partition", "bridge_half", "il6_baseline") and (v == 0).any():
                raise ValueError(f"{field.name} must be positive")


def _exchange(dy, concentrations, index, flow, partition, volumes):
    flux = np.asarray(flow) * (concentrations[0] - concentrations[1:] / np.asarray(partition))
    dy[0, index] -= sum(flux) / volumes[0]
    dy[1:, index] += flux / volumes[1:]


def _local_reactions(t, y, p, vol, normal_supply):
    """Apply the same volumetric reactions in well-mixed sites or tumor grid cells."""
    dy = np.zeros_like(y)
    for site, row in enumerate(y):
        d = dy[site]
        d[:len(STATES)] = binding_rhs(t, row, p.binding)
        bridges = np.array([row[I[f"S_{pop}"]] + row[I[f"L_{pop}"]] for pop in POPULATIONS])
        denominator = p.bridge_half + sum(bridges)
        signal = sum(bridges) / denominator
        resting, active, post = row[I["resting"]:I["post"]+1]
        activate = p.activation * signal * resting
        recover = p.recovery * post
        d[I["resting"]] = recover - activate
        d[I["active"]] = activate - p.desensitization * active
        d[I["post"]] = p.desensitization * active - recover
        for j, pop in enumerate(POPULATIONS):
            count = row[I[pop]]
            births = normal_supply[site] if j == 0 else p.malignant_growth * count
            # Each population draws on the same finite active-effector capacity.
            kills = p.kill_capacity * active * bridges[j] / denominator
            hazard = (kills / count if count > 0 else 0.) + (p.normal_turnover if j == 0 else 0.)
            d[I[pop]] = births - hazard * count
            d[I[f"R20_{pop}"]] += births * p.cd20[j] / (MOLECULES_PER_NMOL * vol[site])
            for species in ("R20", "X1", "X2", "S", "L"):
                idx = I[f"{species}_{pop}"]
                loss = hazard * row[idx]
                d[idx] -= loss
                if species != "R20":
                    d[I["drug_lost"]] += loss * vol[site]   # cumulative nmol
                if species in ("S", "L"):
                    d[I["R3"]] += loss   # surviving effector retains its CD3
        for j, name in enumerate(("IL6_excess", "TNF_excess")):
            d[I[name]] = (p.cytokine_yield[j] * active * signal / (1000 * vol[site])
                          - p.cytokine_decay[j] * row[I[name]])
    return dy


def _rhs(t, state, p, infusion, grid, absent):
    y = state[:-1].reshape(-1, len(LOCAL)).copy()
    # A population with no initial cells, supply, or migration is an invariant
    # zero. Keep numerical Jacobian probes off these physically absent states.
    y[absent] = 0.
    vol = np.asarray(p.volumes) if grid is None else grid.volumes
    supply = p.normal_supply if grid is None else grid.normal_supply
    dy = _local_reactions(t, y, p, vol, supply)
    eliminated = p.clearance * y[0, I["D"]]
    dy[0, I["D"]] += (infusion - eliminated) / vol[0]
    dy[0, I["drug_lost"]] += eliminated
    if grid is None:
        _exchange(dy, y[:, I["D"]], I["D"], p.flow, p.partition, vol)
        for j, name in enumerate(("IL6_excess", "TNF_excess")):
            _exchange(dy, y[:, I[name]], I[name], p.cytokine_flow[j], (1., 1.), vol)
    else:
        grid.transport(dy, y, p)
    rise = p.temperature_gain * np.log1p(max(0., y[0, I["IL6_excess"]]) / p.il6_baseline)
    delta = state[-1] - p.temperature_baseline
    return np.r_[dy.ravel(), p.tracking * (rise - delta) - p.relaxation * delta]


def simulate(p, times, normal, malignant, resting, infusions=(), crs_mapping=None):
    """Start with free receptors. Supply site counts after any pretreatment.

    Infusions are (start day, duration days, amount nmol), contained in the
    simulated interval. Optional calibrated crs_mapping receives the output dict
    and returns study-specific risk(s) for the supplied trajectory.
    """
    return _simulate(p, times, normal, malignant, resting, infusions, crs_mapping, None)


def _simulate(p, times, normal, malignant, resting, infusions, crs_mapping, grid):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Supply increasing finite sample times")
    vol = np.asarray(p.volumes) if grid is None else grid.volumes
    y = np.zeros((len(vol), len(LOCAL)))
    for name, counts, density, receptor in (
        ("normal", normal, p.cd20[0], "R20_normal"),
        ("malignant", malignant, p.cd20[1], "R20_malignant"),
        ("resting", resting, p.cd3, "R3"),
    ):
        counts = np.asarray(counts, dtype=float)
        if counts.shape != (3,) or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f"Invalid initial {name} counts")
        if grid is not None:
            counts = grid.split_extensive(counts)
        y[:, I[name]] = counts
        y[:, INDEX[receptor]] = counts * density / (MOLECULES_PER_NMOL * vol)
    absent = np.zeros_like(y, dtype=bool)
    supply = np.asarray(p.normal_supply) if grid is None else grid.normal_supply
    for pop in POPULATIONS:
        missing = y[:, I[pop]] == 0
        if pop == "normal":
            missing &= supply == 0
        indices = [I[pop], *(I[f"{name}_{pop}"] for name in ("R20", "X1", "X2", "S", "L"))]
        absent[np.ix_(missing, indices)] = True
    segments = {times[0], times[-1]}
    schedule = []
    for start, duration, amount in infusions:
        end = start + duration
        if (not np.isfinite([start, end, amount]).all() or duration <= 0 or amount < 0
                or start < times[0] or end > times[-1] or end <= start):
            raise ValueError("Invalid infusion")
        schedule.append((start, end, amount / duration))
        segments.update((start, end))
    boundaries = sorted(segments)
    state = np.r_[y.ravel(), p.temperature_baseline]
    data = np.empty((len(times), len(state)))
    data[0] = state
    for start, end in zip(boundaries, boundaries[1:]):
        rate = sum(rate for a, b, rate in schedule if a <= start < b)
        mask = (times > start) & (times <= end)
        sample = np.union1d(times[mask], [end])
        sol = solve_ivp(_rhs, (start, end), state, args=(p, rate, grid, absent), method="BDF",
                        jac_sparsity=None if grid is None else grid.sparsity,
                        t_eval=sample, rtol=1e-7, atol=1e-11)
        if not sol.success:
            raise RuntimeError(sol.message)
        data[mask] = sol.y[:, :mask.sum()].T
        state = sol.y[:, -1]
    local = data[:, :-1].reshape(len(times), len(vol), len(LOCAL))
    sites = local if grid is None else grid.aggregate(local)
    out = {name: sites[:, :, i] for name, i in I.items()}
    out.update(days=times, temperature=data[:, -1], blood_IL6=p.il6_baseline + out["IL6_excess"][:, 0],
               total_B=(out["normal"] + out["malignant"]).sum(axis=1),
               tumor_load=out["malignant"].sum(axis=1))
    for pop in POPULATIONS:
        out[f"bridges_{pop}"] = out[f"S_{pop}"] + out[f"L_{pop}"]
    if grid is not None:
        out.update(tumor_x_mm=grid.x, tumor_normal=local[:, 2:, I["normal"]],
                   tumor_malignant=local[:, 2:, I["malignant"]],
                   tumor_free_drug=local[:, 2:, I["D"]])
    if crs_mapping is not None:
        risk = np.asarray(crs_mapping(out), dtype=float)
        if not np.isfinite(risk).all() or ((risk < 0) | (risk > 1)).any():
            raise ValueError("CRS mapping returned invalid probabilities")
        out["crs_risk"] = risk
    return out
