"""Fit the target-depleted PK limit of coupled_bcells to regulatory exposure summaries.

Run with python -m glofitamab_model.calibrate_bcell_pk. Dose in mg, time in days,
concentration in mg/L (= micrograms/mL). Source: FDA Columvi label, 2023,
section 12.3, Table 10. Cycle 6 approximates steady state. The two peripheral
sites reduce exactly to a single peripheral pool when K=1 and Q/V is shared.
Their individual volumes and flows cannot be determined from these data.
"""
from dataclasses import replace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

VSS = 5.6
CYCLE6 = np.array([48.6, 9.44, .59])
FIRST_FULL = np.array([44.5, 9.41, .52])


def cycle_metrics(params, maintenance_hours=2):
    vc, flow, clearance = params
    vp = VSS - vc
    # State is central amount, peripheral amount, integrated exposure, constant 1.
    matrix = np.zeros((4, 4))
    matrix[:2, :2] = [[-(clearance + flow)/vc, flow/vp], [flow/vc, -flow/vp]]
    matrix[2, 0] = 1/vc
    state = np.array([0., 0., 0., 1.])
    metrics = []
    for i, (dose, interval) in enumerate([(2.5, 7), (10, 7)] + [(30, 21)]*5):
        duration = (4 if i < 3 else maintenance_hours)/24
        state[2] = 0
        matrix[0, 3] = dose/duration
        state = expm(matrix*duration) @ state
        peak = state[0]/vc
        matrix[0, 3] = 0
        state = expm(matrix*(interval-duration)) @ state
        metrics.append([state[2], peak, state[0]/vc])
    half_life = -np.log(2)/max(np.linalg.eigvals(matrix[:2, :2]).real)
    return np.array(metrics), half_life


def fit(maintenance_hours=2):
    """Equal relative weight on the three cycle-6 summaries; returns Vc,Q,CL."""
    def residual(p):
        metrics, _ = cycle_metrics(p, maintenance_hours)
        return np.log(metrics[-1]/CYCLE6)
    result = least_squares(residual, [3.3, .65, .62],
                           bounds=([.01, .001, .001], [VSS-.01, 100, 100]))
    if not result.success or np.linalg.norm(result.fun) > .001:
        raise RuntimeError(result.message)
    return result.x


def apply_pk(parameters, tissue_fraction, maintenance_hours=2):
    """Apply fit to coupled Parameters. Caller supplies the normal-tissue share
    of apparent peripheral volume; refit clearance if explicit loss is material.
    """
    if not 0 < tissue_fraction < 1:
        raise ValueError("Specify a peripheral volume share between zero and one")
    vc, q, cl = fit(maintenance_hours)
    shares = np.array([tissue_fraction, 1-tissue_fraction])
    return replace(parameters, volumes=(vc, *((VSS-vc)*shares)), flow=tuple(q*shares),
                   clearance=cl, partition=(1., 1.))


if __name__ == "__main__":
    for hours in (2, 4):
        p = fit(hours)
        m, half = cycle_metrics(p, hours)
        print(f"{hours} h maintenance: Vc,Q,CL={p}; cycle 6={m[-1]}; "
              f"first full={m[2]}; first full % error={100*(m[2]/FIRST_FULL-1)}; "
              f"terminal half-life={half:.3f} days")
