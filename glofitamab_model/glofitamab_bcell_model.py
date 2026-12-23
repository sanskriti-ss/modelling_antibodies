"""
Glofitamab PK/TMDD + normal/malignant B-cell extension
======================================================

This module extends the group's existing 7-state PK/TMDD model.

Original states:
    C, RA, RB, RCA, RCB, RCAB, AP

Extended states:
    C
    RA_N, RA_M       free CD20 on normal and malignant B cells
    RB               free CD3
    RCA_N, RCA_M     glofitamab-CD20 complexes by B-cell type
    RCB              glofitamab-CD3 complex
    RCAB_N, RCAB_M   ternary T-cell-drug-B-cell complexes by B-cell type
    AP               peripheral drug
    B_N, B_M         normal and malignant B-cell populations

Important:
- RCAB_N + RCAB_M is returned as RCAB_nM, so the existing CRS model can
  continue to use the total ternary-complex signal.
- The model splits the CD20 target and ternary complex by B-cell type.
  This is more consistent with the current Python implementation than
  using the report's X1-X5 notation directly.
- B-cell population values can be relative units or cell concentration,
  but B_N and B_M must use the same population unit.
- The B-cell kinetic parameters below are illustrative placeholders.
  They are NOT calibrated clinical parameter estimates.
"""

from typing import Dict, Optional, Sequence, Tuple
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

try:
    from glofitamab_pk_tmdd import (
        PK_PARAMS,
        compute_steady_state_receptors,
        mg_to_nM,
        nM_to_ug_per_mL,
    )
except ImportError:
    from .glofitamab_pk_tmdd import (
        PK_PARAMS,
        compute_steady_state_receptors,
        mg_to_nM,
        nM_to_ug_per_mL,
    )


# ---------------------------------------------------------------------
# B-cell parameters
# ---------------------------------------------------------------------

B_CELL_PARAMS = {
    # Baseline populations before obinutuzumab pretreatment.
    # These are normalized placeholders. Replace with compatible measured
    # cell concentrations or defensible relative population values.
    'B_N_baseline': 1.0,
    'B_M_baseline': 1.0,

    # CD20 molecules per cell. The existing equilibrium module uses
    # 250,000 molecules/cell as its B-cell receptor-density assumption.
    # Keep these separate in case normal and malignant cells differ.
    'CD20_per_normal_cell': 250000.0,
    'CD20_per_malignant_cell': 250000.0,

    # Fraction of each population remaining after obinutuzumab.
    # The existing PK model approximates pretreatment as 90% CD20 depletion.
    # Applying 0.10 to both populations is a simplifying assumption;
    # replace with population-specific evidence if available.
    'pretreat_normal_remaining': 0.10,
    'pretreat_malignant_remaining': 0.10,

    # B-cell population kinetics (1/day).
    # PLACEHOLDERS: require literature support or calibration.
    'normal_recovery_rate': 0.05,
    'malignant_growth_rate': 0.02,

    # Glofitamab-mediated cell killing (1/day at full modeled engagement).
    # PLACEHOLDERS: do not interpret as fitted or experimentally established.
    'k_kill_normal': 0.10,
    'k_kill_malignant': 0.30,

    # RCAB concentration giving half-maximal modeled killing (nM).
    # PLACEHOLDER and distinct from the CRS activation EC50.
    'EC50_kill_normal': 1.0,
    'EC50_kill_malignant': 1.0,
}


def _merge_params(base: dict, overrides: Optional[dict]) -> dict:
    """Return a copy of a parameter dictionary with user overrides."""
    merged = base.copy()
    if overrides:
        merged.update(overrides)
    return merged


def _validate_bcell_params(p: dict) -> None:
    """Catch invalid population and receptor-density inputs early."""
    positive_keys = [
        'B_N_baseline', 'B_M_baseline',
        'CD20_per_normal_cell', 'CD20_per_malignant_cell',
        'normal_recovery_rate',
        'EC50_kill_normal', 'EC50_kill_malignant',
    ]
    for key in positive_keys:
        if p[key] <= 0:
            raise ValueError(f"{key} must be greater than zero.")

    fraction_keys = [
        'pretreat_normal_remaining',
        'pretreat_malignant_remaining',
    ]
    for key in fraction_keys:
        if not 0.0 <= p[key] <= 1.0:
            raise ValueError(f"{key} must be between 0 and 1.")

    nonnegative_keys = [
        'malignant_growth_rate', 'k_kill_normal', 'k_kill_malignant'
    ]
    for key in nonnegative_keys:
        if p[key] < 0:
            raise ValueError(f"{key} cannot be negative.")


def _baseline_cd20_split(pk_params: dict, b_params: dict) -> Tuple[float, float]:
    """
    Split the existing model's baseline CD20 receptor pool between
    normal and malignant B cells.

    The original PK model has:
        CD20_baseline = ksyn_CD20 / kdeg_CD20 = 50 nM

    The split is proportional to (baseline cell population x CD20/cell).
    This preserves the original total baseline CD20 pool.
    """
    total_cd20_nM = pk_params['ksyn_CD20'] / pk_params['kdeg_CD20']

    normal_weight = (
        b_params['B_N_baseline'] * b_params['CD20_per_normal_cell']
    )
    malignant_weight = (
        b_params['B_M_baseline'] * b_params['CD20_per_malignant_cell']
    )
    total_weight = normal_weight + malignant_weight

    normal_fraction = normal_weight / total_weight
    malignant_fraction = malignant_weight / total_weight

    return (
        total_cd20_nM * normal_fraction,
        total_cd20_nM * malignant_fraction,
    )


# ---------------------------------------------------------------------
# Extended 12-state PK/TMDD + B-cell ODE system
# ---------------------------------------------------------------------

def glofitamab_bcell_odes(
    t: float,
    y: np.ndarray,
    pk_params: dict,
    b_params: dict,
    cd20_normal_baseline_nM: float,
    cd20_malignant_baseline_nM: float,
) -> np.ndarray:
    """
    Extended ODEs.

    State vector:
      y[0]  C          free drug in central compartment (nM)
      y[1]  RA_N       free CD20 on normal B cells (nM)
      y[2]  RA_M       free CD20 on malignant B cells (nM)
      y[3]  RB         free CD3 (nM)
      y[4]  RCA_N      drug-CD20 complex on normal B cells (nM)
      y[5]  RCA_M      drug-CD20 complex on malignant B cells (nM)
      y[6]  RCB        drug-CD3 complex (nM)
      y[7]  RCAB_N     ternary complex on normal B cells (nM)
      y[8]  RCAB_M     ternary complex on malignant B cells (nM)
      y[9]  AP         peripheral drug amount (nM*L)
      y[10] B_N        normal B-cell population
      y[11] B_M        malignant B-cell population
    """
    # Clamp tiny numerical negatives before evaluating nonlinear rates.
    (
        C, RA_N, RA_M, RB, RCA_N, RCA_M, RCB,
        RCAB_N, RCAB_M, AP, B_N, B_M
    ) = np.maximum(y, 0.0)

    # Existing PK parameters (same names and values as the group's model).
    CL = pk_params['CL']
    Vc = pk_params['Vc']
    Vp = pk_params['Vp']
    Q = pk_params['Q']

    kon1 = pk_params['kon_CD20']
    koff1 = pk_params['koff_CD20']
    kon2 = pk_params['kon_CD3']
    koff2 = pk_params['koff_CD3']

    # Preserve the original model's cross-arm association assumptions.
    kon3 = kon1
    koff3 = koff2
    kon4 = kon2
    koff4 = koff1

    kdegA = pk_params['kdeg_CD20']
    ksynB = pk_params['ksyn_CD3']
    kdegB = pk_params['kdeg_CD3']

    kintA = pk_params['kint_CD20']
    kintB = pk_params['kint_CD3']
    kintAB = pk_params['kint_RCAB']

    # Keep the same time-varying TMDD clearance used in the original model.
    CL_TMDD = pk_params['CL_TMDD_0'] * np.exp(
        -t / pk_params['tau_TMDD']
    )

    # Calculate the active ternary-complex signal separately for each
    # B-cell population. These are used for cell killing.
    engagement_N = RCAB_N / (
        b_params['EC50_kill_normal'] + RCAB_N
    )
    engagement_M = RCAB_M / (
        b_params['EC50_kill_malignant'] + RCAB_M
    )

    # Convert engagement into effective cell-killing rates (1/day).
    cell_kill_N = b_params['k_kill_normal'] * engagement_N
    cell_kill_M = b_params['k_kill_malignant'] * engagement_M

    # Make CD20 receptor synthesis depend on the corresponding B-cell pool.
    # The original total CD20 baseline is split between normal and malignant
    # cells in _baseline_cd20_split().
    ksynA_N = (
        kdegA * cd20_normal_baseline_nM
        * B_N / b_params['B_N_baseline']
    )
    ksynA_M = (
        kdegA * cd20_malignant_baseline_nM
        * B_M / b_params['B_M_baseline']
    )

    # Sum target-specific receptor and complex pools where the original
    # model had one aggregate CD20 target.
    RA_total = RA_N + RA_M
    RCA_total = RCA_N + RCA_M
    RCAB_total = RCAB_N + RCAB_M

    # 1) Free drug in central compartment.
    dC = (
        -(CL + CL_TMDD) * C / Vc
        - kon1 * C * RA_total + koff1 * RCA_total
        - kon2 * C * RB + koff2 * RCB
        - Q / Vc * C + Q / Vp * AP / Vc
    )

    # 2) Free CD20 on normal B cells.
    # The extra cell_kill_N term removes surface receptor when the
    # corresponding normal B cell is eliminated.
    dRA_N = (
        ksynA_N
        - kdegA * RA_N
        - cell_kill_N * RA_N
        - kon1 * C * RA_N + koff1 * RCA_N
        - kon4 * RCB * RA_N + koff4 * RCAB_N
    )

    # 3) Free CD20 on malignant B cells.
    dRA_M = (
        ksynA_M
        - kdegA * RA_M
        - cell_kill_M * RA_M
        - kon1 * C * RA_M + koff1 * RCA_M
        - kon4 * RCB * RA_M + koff4 * RCAB_M
    )

    # 4) Free CD3. It can bind free drug or either CD20-bound drug complex.
    dRB = (
        ksynB - kdegB * RB
        - kon2 * C * RB + koff2 * RCB
        - kon3 * RCA_total * RB + koff3 * RCAB_total
    )

    # 5) Drug-CD20 complex on normal B cells.
    dRCA_N = (
        kon1 * C * RA_N
        - (koff1 + kintA + cell_kill_N) * RCA_N
        - kon3 * RCA_N * RB + koff3 * RCAB_N
    )

    # 6) Drug-CD20 complex on malignant B cells.
    dRCA_M = (
        kon1 * C * RA_M
        - (koff1 + kintA + cell_kill_M) * RCA_M
        - kon3 * RCA_M * RB + koff3 * RCAB_M
    )

    # 7) Drug-CD3 complex. It can form a ternary complex with either
    # normal-cell or malignant-cell CD20.
    dRCB = (
        kon2 * C * RB
        - (koff2 + kintB) * RCB
        - kon4 * RCB * RA_total
        + koff4 * RCAB_total
    )

    # 8) T-cell-drug-normal-B-cell ternary complex.
    dRCAB_N = (
        kon3 * RCA_N * RB + kon4 * RCB * RA_N
        - (koff3 + koff4 + kintAB + cell_kill_N) * RCAB_N
    )

    # 9) T-cell-drug-malignant-B-cell ternary complex.
    dRCAB_M = (
        kon3 * RCA_M * RB + kon4 * RCB * RA_M
        - (koff3 + koff4 + kintAB + cell_kill_M) * RCAB_M
    )

    # 10) Peripheral drug compartment (unchanged from original model).
    dAP = Q * C - Q / Vp * AP

    # 11) Normal B-cell population: recovery toward baseline minus killing.
    dB_N = (
        b_params['normal_recovery_rate']
        * (b_params['B_N_baseline'] - B_N)
        - cell_kill_N * B_N
    )

    # 12) Malignant B-cell population: tumor growth minus killing.
    dB_M = (
        b_params['malignant_growth_rate'] * B_M
        - cell_kill_M * B_M
    )

    return np.array([
        dC, dRA_N, dRA_M, dRB, dRCA_N, dRCA_M,
        dRCB, dRCAB_N, dRCAB_M, dAP, dB_N, dB_M
    ])


# ---------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------

def simulate_bcell_pk(
    doses: Optional[Sequence[Tuple[float, float]]] = None,
    t_end_extra: float = 21.0,
    pk_params: Optional[dict] = None,
    bcell_params: Optional[dict] = None,
    obinutuzumab_pretreat: bool = True,
    points_per_segment: int = 150,
) -> Dict[str, np.ndarray]:
    """
    Simulate PK, binding, and normal/malignant B-cell dynamics together.

    Parameters
    ----------
    doses:
        List of (day, dose_mg) tuples. If omitted, uses the repository's
        step-up schedule: 2.5 mg, 10 mg, then 30 mg every 21 days.
    t_end_extra:
        Days simulated after the final dose.
    pk_params:
        Optional overrides for the existing PK_PARAMS dictionary.
    bcell_params:
        Optional overrides for B_CELL_PARAMS.
    obinutuzumab_pretreat:
        If True, initializes both B-cell populations at their configured
        post-pretreatment remaining fractions. This mirrors the original
        model's simplified 90% CD20 depletion assumption.
    points_per_segment:
        Number of output points for each interval between doses.

    Returns
    -------
    Dictionary with PK, receptor, complex, and B-cell timecourses.
    """
    pk = _merge_params(PK_PARAMS, pk_params)
    bp = _merge_params(B_CELL_PARAMS, bcell_params)
    _validate_bcell_params(bp)

    if doses is None:
        doses = [(7.0, 2.5), (14.0, 10.0)]
        doses += [(28.0 + 21.0 * i, 30.0) for i in range(10)]
    else:
        doses = list(doses)

    if not doses:
        raise ValueError("Provide at least one dose as (day, dose_mg).")
    if any(day < 0 or dose < 0 for day, dose in doses):
        raise ValueError("Dose days and dose amounts must be nonnegative.")
    if sorted(doses, key=lambda x: x[0]) != doses:
        raise ValueError("Doses must be ordered by administration day.")

    # Split the original model's 50 nM baseline CD20 pool between the
    # normal and malignant B-cell populations.
    cd20_N_base, cd20_M_base = _baseline_cd20_split(pk, bp)

    if obinutuzumab_pretreat:
        remaining_N = bp['pretreat_normal_remaining']
        remaining_M = bp['pretreat_malignant_remaining']
    else:
        remaining_N = 1.0
        remaining_M = 1.0

    # Baseline free CD3 is unchanged from the original PK model.
    receptor_ss = compute_steady_state_receptors(pk)
    RB0 = receptor_ss['RB0']

    # Initial receptor pools are reduced in proportion to the remaining
    # B-cell populations after pretreatment.
    RA_N0 = cd20_N_base * remaining_N
    RA_M0 = cd20_M_base * remaining_M

    B_N0 = bp['B_N_baseline'] * remaining_N
    B_M0 = bp['B_M_baseline'] * remaining_M

    # Extended state vector:
    # [C, RA_N, RA_M, RB, RCA_N, RCA_M, RCB,
    #  RCAB_N, RCAB_M, AP, B_N, B_M]
    y_current = np.array([
        0.0, RA_N0, RA_M0, RB0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, B_N0, B_M0
    ], dtype=float)

    t_current = 0.0
    all_t = []
    all_y = []

    t_end = doses[-1][0] + t_end_extra

    def solve_segment(t0: float, t1: float, y0: np.ndarray):
        if t1 <= t0:
            return None
        t_eval = np.linspace(
            t0, t1, max(int(points_per_segment), 2)
        )
        return solve_ivp(
            glofitamab_bcell_odes,
            (t0, t1),
            y0,
            args=(pk, bp, cd20_N_base, cd20_M_base),
            method='Radau',
            t_eval=t_eval,
            rtol=1e-8,
            atol=1e-10,
            max_step=0.5,
        )

    for dose_day, dose_mg in doses:
        # Integrate to the next dose.
        sol = solve_segment(t_current, dose_day, y_current)
        if sol is not None:
            if not sol.success:
                raise RuntimeError(f"PK/B-cell solver failed: {sol.message}")
            if all_t:
                all_t.append(sol.t[1:])
                all_y.append(sol.y[:, 1:])
            else:
                all_t.append(sol.t)
                all_y.append(sol.y)
            y_current = sol.y[:, -1].copy()

        # Apply IV bolus to the central drug concentration.
        y_current[0] += mg_to_nM(dose_mg, pk['Vc'], pk['MW'])

        # The dose is represented as a right-continuous jump at dose_day.
        # Replace the last stored value at this same time with the
        # post-dose state, avoiding duplicate time points.
        if all_t and len(all_t[-1]) > 0 and np.isclose(all_t[-1][-1], dose_day):
            all_y[-1][:, -1] = y_current

        t_current = dose_day

    # Final washout after the last dose.
    sol = solve_segment(t_current, t_end, y_current)
    if sol is not None:
        if not sol.success:
            raise RuntimeError(f"PK/B-cell solver failed: {sol.message}")
        if all_t:
            all_t.append(sol.t[1:])
            all_y.append(sol.y[:, 1:])
        else:
            all_t.append(sol.t)
            all_y.append(sol.y)

    t = np.concatenate(all_t)
    y = np.concatenate(all_y, axis=1)

    # Recombine normal and malignant states for compatibility with the
    # existing PK/CRS plotting and downstream functions.
    C = y[0]
    RA_N, RA_M = y[1], y[2]
    RB = y[3]
    RCA_N, RCA_M = y[4], y[5]
    RCB = y[6]
    RCAB_N, RCAB_M = y[7], y[8]
    AP = y[9]
    B_N, B_M = y[10], y[11]

    RCAB_total = RCAB_N + RCAB_M

    # Total CD20 includes free and complex-bound receptor in each population.
    CD20_total_N = RA_N + RCA_N + RCAB_N
    CD20_total_M = RA_M + RCA_M + RCAB_M
    CD20_total = CD20_total_N + CD20_total_M

    result = {
        't_days': t,
        'C_nM': C,
        'C_ug_mL': np.array([
            nM_to_ug_per_mL(c, pk['MW']) for c in C
        ]),

        # Aggregate names preserve compatibility with the original model.
        'RA_nM': RA_N + RA_M,
        'RB_nM': RB,
        'RCA_nM': RCA_N + RCA_M,
        'RCB_nM': RCB,
        'RCAB_nM': RCAB_total,
        'AP_nM': AP,

        # Population-specific target and complex states.
        'RA_normal_nM': RA_N,
        'RA_malignant_nM': RA_M,
        'RCA_normal_nM': RCA_N,
        'RCA_malignant_nM': RCA_M,
        'RCAB_normal_nM': RCAB_N,
        'RCAB_malignant_nM': RCAB_M,

        # B-cell population outputs.
        'B_normal': B_N,
        'B_malignant': B_M,
        'B_total': B_N + B_M,

        # Total CD20 pools, including bound receptors.
        'CD20_total_normal_nM': CD20_total_N,
        'CD20_total_malignant_nM': CD20_total_M,
        'CD20_total_nM': CD20_total,

        'dose_times': [d[0] for d in doses],
        'dose_amounts': [d[1] for d in doses],
        'pk_params': pk,
        'bcell_params': bp,
    }

    return result


# ---------------------------------------------------------------------
# CRS integration and plotting
# ---------------------------------------------------------------------

def simulate_bcell_and_crs(
    doses: Optional[Sequence[Tuple[float, float]]] = None,
    t_end_extra: float = 21.0,
    pk_params: Optional[dict] = None,
    bcell_params: Optional[dict] = None,
    crs_params: Optional[dict] = None,
    obinutuzumab_pretreat: bool = True,
) -> Dict[str, dict]:
    """
    Run the extended PK/B-cell model, then pass total RCAB to the existing
    CRS model. Requires glofitamab_crs_model.py in the same package.
    """
    try:
        from glofitamab_crs_model import simulate_crs_timecourse
    except ImportError:
        from .glofitamab_crs_model import simulate_crs_timecourse

    pk_result = simulate_bcell_pk(
        doses=doses,
        t_end_extra=t_end_extra,
        pk_params=pk_params,
        bcell_params=bcell_params,
        obinutuzumab_pretreat=obinutuzumab_pretreat,
    )

    # The existing CRS model consumes t_days and RCAB_nM. The extended
    # model returns RCAB_nM = RCAB_normal + RCAB_malignant.
    crs_result = simulate_crs_timecourse(
        pk_result,
        crs_params=crs_params,
        dose_number=1,
    )

    return {'pk_bcell': pk_result, 'crs': crs_result}


def plot_bcell_results(
    result: Dict[str, np.ndarray],
    savepath: Optional[str] = None,
):
    """Plot B-cell populations, CD20 pools, and target-specific RCAB."""
    t = result['t_days']

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel 1: Normal and malignant B-cell populations.
    axes[0, 0].plot(t, result['B_normal'], label='Normal B cells', lw=2)
    axes[0, 0].plot(t, result['B_malignant'], label='Malignant B cells', lw=2)
    axes[0, 0].plot(t, result['B_total'], label='Total B cells',
                    lw=1.5, ls='--')
    axes[0, 0].set_xlabel('Time (days)')
    axes[0, 0].set_ylabel('B-cell population (model units)')
    axes[0, 0].set_title('Normal vs Malignant B-cell Dynamics')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Panel 2: Total CD20 receptor pool by B-cell type.
    axes[0, 1].plot(
        t, result['CD20_total_normal_nM'],
        label='Normal-cell CD20', lw=2
    )
    axes[0, 1].plot(
        t, result['CD20_total_malignant_nM'],
        label='Malignant-cell CD20', lw=2
    )
    axes[0, 1].plot(
        t, result['CD20_total_nM'],
        label='Total CD20', lw=1.5, ls='--'
    )
    axes[0, 1].set_xlabel('Time (days)')
    axes[0, 1].set_ylabel('CD20 receptor concentration (nM)')
    axes[0, 1].set_title('Dynamic CD20 Availability')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Panel 3: T-cell-drug-B-cell ternary complexes by target type.
    axes[1, 0].plot(
        t, result['RCAB_normal_nM'],
        label='Normal B-cell RCAB', lw=2
    )
    axes[1, 0].plot(
        t, result['RCAB_malignant_nM'],
        label='Malignant B-cell RCAB', lw=2
    )
    axes[1, 0].plot(
        t, result['RCAB_nM'],
        label='Total RCAB', lw=1.5, ls='--'
    )
    axes[1, 0].set_xlabel('Time (days)')
    axes[1, 0].set_ylabel('Ternary complex (nM)')
    axes[1, 0].set_title('Ternary Complex Formation')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Panel 4: Drug concentration.
    axes[1, 1].plot(t, result['C_nM'], lw=2, label='Free glofitamab')
    axes[1, 1].set_xlabel('Time (days)')
    axes[1, 1].set_ylabel('Free drug (nM)')
    axes[1, 1].set_title('Glofitamab PK')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    for ax in axes.flat:
        for dose_day in result['dose_times']:
            ax.axvline(dose_day, color='gray', ls=':', alpha=0.25)

    fig.suptitle('Glofitamab PK/TMDD with Normal and Malignant B-cell Dynamics')
    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches='tight')
        print(f"Saved figure to {savepath}")
    else:
        plt.show()


if __name__ == "__main__":
    # Example: first 2.5 mg step-up dose after modeled obinutuzumab
    # pretreatment. The B-cell parameter values above are illustrative
    # placeholders and should be calibrated before interpreting results.
    first_dose_result = simulate_bcell_pk(
        doses=[(7.0, 2.5)],
        t_end_extra=7.0,
        obinutuzumab_pretreat=True,
    )

    print("Peak total RCAB (nM):", np.max(first_dose_result['RCAB_nM']))
    print("Final normal B cells:", first_dose_result['B_normal'][-1])
    print("Final malignant B cells:", first_dose_result['B_malignant'][-1])

    plot_bcell_results(first_dose_result)
