"""Local binding subsystem of the proposed B-cell model (flux register R1–R7).

Concentrations use nM in one common site volume. Rates are effective macroscopic
rates per day, including multiplicity and contact effects. Call once per site.
No numerical values are assigned to unresolved rates.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


POPULATIONS = ("normal", "malignant")
STATES = ("D", "R3", "Y") + tuple(
    f"{species}_{pop}" for pop in POPULATIONS
    for species in ("R20", "X1", "X2", "S", "L")
)
INDEX = {name: i for i, name in enumerate(STATES)}


@dataclass(frozen=True)
class BindingRates:
    """Forward (nM^-1 day^-1) and reverse (day^-1) constants in R1–R7 order."""
    forward: tuple
    reverse: tuple

    def __post_init__(self):
        rates = np.asarray([self.forward, self.reverse], dtype=float)
        if rates.shape != (2, 7) or not np.all(np.isfinite(rates) & (rates > 0)):
            raise ValueError("Supply seven positive finite forward and reverse rates")
        k1, k2, k3, k4, k5, k6, k7 = np.log(rates[0]) - np.log(rates[1])
        if max(abs(k1 + k4 - k3 - k5), abs(k2 + k6 - k4 - k7)) > 1e-6:
            raise ValueError("Association constants violate reversible cycle balance")


def _reactions():
    yield 2, "D", "R3", "Y"
    for pop in POPULATIONS:
        r, x1, x2, s, l = (f"{name}_{pop}" for name in ("R20", "X1", "X2", "S", "L"))
        yield 0, "D", r, x1
        yield 1, x1, r, x2
        yield 3, x1, "R3", s
        yield 4, "Y", r, s
        yield 5, x2, "R3", l
        yield 6, s, r, l


REACTIONS = tuple((k, INDEX[a], INDEX[b], INDEX[c]) for k, a, b, c in _reactions())


def binding_rhs(time_days, concentrations, rates):
    """Signed concentration changes from binding only, suitable for a coupled RHS."""
    changes = np.zeros(len(STATES))
    for k, a, b, c in REACTIONS:
        flux = (rates.forward[k] * concentrations[a] * concentrations[b]
                - rates.reverse[k] * concentrations[c])
        changes[a] -= flux
        changes[b] -= flux
        changes[c] += flux
    return changes


def simulate_binding(initial, rates, times_days):
    """Integrate a closed site. Omitted species start at zero."""
    times = np.asarray(times_days, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("times_days must be finite and strictly increasing")
    y0 = np.zeros(len(STATES))
    for name, value in initial.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid initial concentration for {name}")
        y0[INDEX[name]] = value
    result = solve_ivp(binding_rhs, (times[0], times[-1]), y0, args=(rates,),
                       method="BDF", t_eval=times, rtol=1e-8, atol=1e-11)
    if not result.success:
        raise RuntimeError(result.message)
    output = dict(zip(STATES, result.y))
    for pop in POPULATIONS:
        output[f"bridges_{pop}"] = output[f"S_{pop}"] + output[f"L_{pop}"]
    return output
