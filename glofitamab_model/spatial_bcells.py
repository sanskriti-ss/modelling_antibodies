"""Hybrid blood/tissue ODE and one-dimensional tumor drug penetration model.

For fixed effective tumor depth L, dD/dt = D_diff d²D/dx² + local binding.
The proximal blood boundary delivers Q_M*(D_blood-D_surface/K_M) nmol/day,
shared as an equal/opposite flux with blood; the distal boundary has zero flux.
D_surface is approximated by the first cell mean. This is an effective
perivascular depth, not a spherical lesion radius. Each control volume has the
same bridge, cell growth/depletion, effector activation and cytokine reactions
as the three-site model. Cells and surface-bound species are immobile.
"""

from operator import index

import numpy as np
from scipy.sparse import lil_matrix

from .coupled_bcells import I, LOCAL, _exchange, _simulate


class _TumorGrid:
    def __init__(self, p, n, length, diffusivity):
        if isinstance(n, (bool, np.bool_)) or index(n) <= 0:
            raise ValueError("n_tumor must be a positive integer")
        if not np.isfinite(length) or length <= 0:
            raise ValueError("length_mm must be finite and positive")
        if not np.isfinite(diffusivity) or diffusivity < 0:
            raise ValueError("diffusivity_mm2_day must be finite and nonnegative")
        self.n = index(n)
        dx = length / self.n
        self.x = (np.arange(self.n) + .5) * dx
        self.diffusion_rate = diffusivity / dx**2
        self.volumes = self.split_extensive(p.volumes)
        self.normal_supply = self.split_extensive(p.normal_supply)
        self.cytokine_flows = [np.r_[q, np.full(self.n, qt / self.n)]
                               for q, qt in p.cytokine_flow]
        self.sparsity = self._jacobian_pattern()

    def split_extensive(self, three_sites):
        blood, tissue, tumor = three_sites
        return np.r_[blood, tissue, np.full(self.n, tumor / self.n)]

    def transport(self, dy, y, p):
        # The first three rows are plasma, normal tissue, and proximal tumor.
        drug = I["D"]
        _exchange(dy[:3], y[:3, drug], drug, p.flow, p.partition, self.volumes[:3])
        # Equal volumes: a concentration flux leaving one bin enters the next.
        contributions = self.diffusion_rate * np.diff(y[2:, drug])
        dy[2:-1, drug] += contributions
        dy[3:, drug] -= contributions
        # Distributed cytokine return is retained from the well-mixed model.
        for field, flows in zip(("IL6_excess", "TNF_excess"), self.cytokine_flows):
            k = I[field]
            _exchange(dy, y[:, k], k, flows, 1., self.volumes)

    def aggregate(self, local):
        tumor = local[:, 2:, :]
        totals = tumor.mean(axis=1)
        for name in ("normal", "malignant", "resting", "active", "post", "drug_lost"):
            totals[:, I[name]] = tumor[:, :, I[name]].sum(axis=1)
        return np.concatenate((local[:, :2, :], totals[:, None, :]), axis=1)

    def _jacobian_pattern(self):
        sites, width = len(self.volumes), len(LOCAL)
        size = sites * width + 1
        pattern = lil_matrix((size, size), dtype=bool)
        for i in range(sites):
            rows = slice(i * width, (i + 1) * width)
            pattern[rows, rows] = True
            for field in ("IL6_excess", "TNF_excess"):
                j = I[field]
                pattern[j, i*width+j] = pattern[i*width+j, j] = True
        for a, b in [(0, 1), (0, 2), *((i-1, i) for i in range(3, sites))]:
            ai, bi = a*width + I["D"], b*width + I["D"]
            pattern[ai, bi] = pattern[bi, ai] = True
        pattern[-1, I["IL6_excess"]] = pattern[-1, -1] = True
        return pattern.tocsr()


def simulate_spatial(p, times, normal, malignant, resting, infusions=(), *,
                     n_tumor=4, length_mm=1., diffusivity_mm2_day=1.1232, crs_mapping=None):
    """Simulate with initially uniform tumor cell density and free receptors.

    Inputs and site-aggregated outputs follow coupled_bcells.simulate.
    tumor_x_mm contains grid centers; tumor_normal and tumor_malignant contain
    counts per control volume; tumor_free_drug contains nM (time by depth).
    For a single grid cell the system is the original three-site ODE.
    """
    grid = _TumorGrid(p, n_tumor, length_mm, diffusivity_mm2_day)
    return _simulate(p, times, normal, malignant, resting, infusions, crs_mapping, grid)
