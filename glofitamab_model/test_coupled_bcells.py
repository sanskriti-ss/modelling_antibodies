"""Synthetic conservation and causal-chain checks; parameters are test fixtures."""
import unittest
import numpy as np
from .coupled_bcells import BindingRates, Parameters, simulate, MOLECULES_PER_NMOL


class CouplingTest(unittest.TestCase):
    def test_stepup(self):
        p = Parameters(binding=BindingRates((2.,)*7, (1.,)*7), volumes=(1., 2., .5),
                       flow=(2., 1.), partition=(1., 1.), clearance=.1,
                       cd20=(1e5, 2e5), cd3=8e4, normal_supply=(0.,)*3,
                       normal_turnover=0., malignant_growth=.01, bridge_half=.01,
                       activation=2., desensitization=.4, recovery=.2, kill_capacity=.4,
                       cytokine_yield=(1e-5, 2e-5), cytokine_flow=((2., 1.), (1., .5)),
                       cytokine_decay=(1., 2.), il6_baseline=1., temperature_baseline=37.,
                       temperature_gain=.8, tracking=3., relaxation=.5)
        days = np.linspace(0, 4, 41)
        counts = ([1e9, 2e9, 0], [0, 0, 1e9], [2e9, 1e9, 1e9])
        control = simulate(p, days, *counts)
        result = simulate(p, days, *counts, infusions=[(.03, .04, 2.), (1.97, .15, 4.)])
        np.testing.assert_allclose(control["temperature"], 37.)
        np.testing.assert_allclose(control["tumor_load"], 1e9*np.exp(.01*days), rtol=1e-6)
        drug = result["D"] + result["Y"]
        cd3 = result["R3"] + result["Y"]
        for j, pop in enumerate(("normal", "malignant")):
            r, x1, x2, s, l = (result[f"{n}_{pop}"] for n in ("R20", "X1", "X2", "S", "L"))
            drug += x1 + x2 + s + l
            cd3 += s + l
            np.testing.assert_allclose((r+x1+2*x2+s+2*l)*p.volumes,
                                       result[pop]*p.cd20[j]/MOLECULES_PER_NMOL, atol=1e-9)
            self.assertLess(result[pop][-1].sum(), control[pop][-1].sum())
        delivered = 2*np.clip((days-.03)/.04, 0, 1) + 4*np.clip((days-1.97)/.15, 0, 1)
        np.testing.assert_allclose((drug*p.volumes+result["drug_lost"]).sum(axis=1),
                                   delivered, atol=1e-7)
        np.testing.assert_allclose(cd3*p.volumes, result["R3"][0]*p.volumes*np.ones_like(cd3),
                                   atol=1e-9)
        for field in ("IL6_excess", "TNF_excess", "active"):
            self.assertTrue((result[field].max(axis=0)>0).all())
        self.assertGreater(result["temperature"].max(), 37.)
        self.assertNotIn("crs_risk", result)
