"""Physical and population-accounting regression checks with synthetic parameters."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.linalg import expm

from .coupled_bcells import BindingRates, MOLECULES_PER_NMOL, Parameters, simulate
from .spatial_bcells import simulate_spatial


class SpatialBCellTest(unittest.TestCase):
    def setUp(self):
        self.p = Parameters(
            binding=BindingRates((2.,) * 7, (1.,) * 7),
            volumes=(1., 2., .5), flow=(2., 1.), partition=(.9, 1.2),
            clearance=.1, cd20=(1e5, 2e5), cd3=8e4,
            normal_supply=(1e6, 2e6, 1e5), normal_turnover=.02, malignant_growth=.03,
            bridge_half=.01, activation=2., desensitization=.4, recovery=.2,
            kill_capacity=.4, cytokine_yield=(1e-5, 2e-5),
            cytokine_flow=((2., 1.), (1., .5)), cytokine_decay=(1., 2.),
            il6_baseline=1., temperature_baseline=37., temperature_gain=.8,
            tracking=3., relaxation=.5)
        self.counts = ([1e8, 2e8, 1e7], [1e7, 0., 3e8], [2e8, 1e8, 1e8])
        self.days = np.array([0., .03, .05, .07, .1, .25, .4, .75, 1.])
        self.doses = [(.03, .04, 2.), (.25, .15, 4.)]

    def test_one_bin_matches_compartment_model(self):
        legacy = simulate(self.p, self.days, *self.counts, infusions=self.doses)
        spatial = simulate_spatial(self.p, self.days, *self.counts,
                                   infusions=self.doses, n_tumor=1)
        for field, expected in legacy.items():
            with self.subTest(field=field):
                np.testing.assert_allclose(spatial[field], expected, rtol=2e-5, atol=1e-7)

    def test_spatial_counts_and_reaction_invariants(self):
        result = simulate_spatial(self.p, self.days, *self.counts,
                                  infusions=self.doses, n_tumor=3)
        vol = np.asarray(self.p.volumes)
        for pop in ("normal", "malignant"):
            bins = result[f"tumor_{pop}"]
            self.assertEqual(bins.shape, (len(self.days), 3))
            self.assertTrue((bins >= 0).all())
            np.testing.assert_allclose(bins.sum(axis=1), result[pop][:, 2])
        np.testing.assert_allclose(result["total_B"],
                                   (result["normal"] + result["malignant"]).sum(axis=1))
        np.testing.assert_allclose(result["tumor_load"], result["malignant"].sum(axis=1))
        self.assertLess(result["tumor_load"][-1],
                        sum(self.counts[1]) * np.exp(self.p.malignant_growth * self.days[-1]))
        drug = result["D"] + result["Y"]
        cd3 = result["R3"] + result["Y"]
        for pop, density in zip(("normal", "malignant"), self.p.cd20):
            free, x1, x2, single, locked = (
                result[f"{species}_{pop}"] for species in ("R20", "X1", "X2", "S", "L"))
            np.testing.assert_allclose((free + x1 + 2*x2 + single + 2*locked) * vol,
                                       result[pop] * density / MOLECULES_PER_NMOL,
                                       rtol=2e-6, atol=1e-9)
            drug += x1 + x2 + single + locked
            cd3 += single + locked
        initial_cd3 = np.asarray(self.counts[2]) * self.p.cd3 / MOLECULES_PER_NMOL
        np.testing.assert_allclose(cd3 * vol, np.broadcast_to(initial_cd3, cd3.shape),
                                   rtol=2e-6, atol=1e-9)
        infused = sum(amount * np.clip((self.days - start) / duration, 0, 1)
                      for start, duration, amount in self.doses)
        np.testing.assert_allclose((drug * vol + result["drug_lost"]).sum(axis=1),
                                   infused, rtol=2e-6, atol=1e-8)

    def test_absent_b_cell_populations_stay_zero_during_stepup(self):
        # Regression for spurious Jacobian perturbations at zero counts in
        # a refined grid; these used to stop BDF in the third dosing interval.
        from .plot_coupled_timecourses import scenario
        p = scenario()
        counts = ([4e6*p.volumes[0], 2e9, 0.], [0., 0., 1e9], [2e9, 1e9, 1e9])
        doses = [(day, 4/24, mg*1e6/197000) for day, mg in ((0, 2.5), (7, 10), (14, 30))]
        out = simulate_spatial(p, [0., 7., 14., 35.], *counts, infusions=doses, n_tumor=8)
        np.testing.assert_array_equal(out["tumor_normal"], 0.)
        np.testing.assert_array_equal(out["malignant"][:, :2], 0.)
        self.assertGreater(out["tumor_load"][-1], 0.)
        self.assertLess(out["tumor_load"][-1], out["tumor_load"][0])

    def test_diffusion_against_two_bin_exact_solution(self):
        # No receptors, no normal-cell source, no losses: linear PK only.
        # A constant infusion makes the four-state augmented system solvable
        # by a matrix exponential, independently of the nonlinear BDF solver.
        p = replace(self.p, normal_supply=(0.,)*3, clearance=0., flow=(0., .7),
                    partition=(1., 1.4))
        days = np.linspace(0., 1., 9)
        empty_sites = ([0., 0., 0.],) * 3
        n = 2
        length = .8
        dx = length/n
        vc, _, vt = p.volumes
        q = p.flow[1]
        k = p.partition[1]
        v = vt/n
        for diffusivity in (0., .08):
            with self.subTest(diffusivity=diffusivity):
                run = simulate_spatial(p, days, *empty_sites, infusions=[(0., 1., 1.)],
                                       n_tumor=n, length_mm=length,
                                       diffusivity_mm2_day=diffusivity)
                h = diffusivity / dx**2
                matrix = np.array([[-q/vc, q/(k*vc), 0., 1./vc],
                                   [q/v, -q/(k*v)-h, h, 0.],
                                   [0., h, -h, 0.],
                                   [0., 0., 0., 0.]])
                exact = np.array([expm(matrix*t)[:, -1] for t in days])
                np.testing.assert_allclose(run["tumor_x_mm"], [dx/2, 3*dx/2])
                np.testing.assert_allclose(run["D"][:, 0], exact[:, 0], rtol=3e-6, atol=1e-8)
                np.testing.assert_allclose(run["tumor_free_drug"], exact[:, 1:3],
                                           rtol=3e-6, atol=1e-8)
                np.testing.assert_allclose(run["D"][:, 2], exact[:, 1:3].mean(axis=1),
                                           rtol=3e-6, atol=1e-8)
