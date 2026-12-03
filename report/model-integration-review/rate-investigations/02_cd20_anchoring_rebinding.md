# Second missing item: second-CD20 anchoring / rebinding

Status: literature investigation only. No direct matched glofitamab second-arm association coefficient was identified. No simulation code, active parameter values, report prose, or report equations changed.

## Directly relevant primary evidence

Bondza S, ten Broeke T, Nestor M, Leusen JHW, Buijs J. Bivalent binding on cells varies between anti-CD20 antibodies and is dose-dependent. mAbs. 2020;12(1):1792673. DOI https://doi.org/10.1080/19420862.2020.1792673 . PMID 32744151; PMCID PMC7531561. Original full-text XML retrieved from Europe PMC and saved under sources/cd20-rate-search/bondza2020.xml. This study uses live Daudi cells and FITC-labeled obinutuzumab, rituximab, and ofatumumab. Do not infer assay temperature from cell-culture temperature; the checked real-time assay paragraph does not explicitly specify a temperature.

Results, section on fitting established kinetic models / Figure 6: the explicit bivalent model approximated OFA and RTX traces but could not reliably identify second-arm kinetic constants for either; it did not suitably describe OBI traces. A 1:2 parallel-interaction model represented the traces better. In that parallel model, ka2/kd2 describe a second apparent binding component, NOT the sequential second-CD20 reaction in the model diagram. They cannot be copied as anchoring rates.

Discussion: spatially clustered/oligomeric CD20, high local epitope concentration, surface crowding, and rapid establishment of bound fractions make microscopic second-arm parameters difficult to identify. OBI and RTX show concentration-dependent destabilization; apparent off-rate decreases as the surface becomes less occupied. These findings support making effective anchoring depend on available local targets, rather than assuming an invariant enhancement factor.

Useful assay-specific constraints, not microscopic second-arm rates:
- Table 1 OBI strong apparent component: ka=6.99e4 M^-1 s^-1, kd=1.56e-5 s^-1, KD=0.224 nM; contribution approximately 60 percent under the reported standard trace. Calculated dissociation half-life 12.34 h.
- Table 1 OBI weak apparent component: ka=4.82e4 M^-1 s^-1, kd=9.21e-4 s^-1, KD=19.1 nM; calculated half-life 12.54 min.
- Table 3 OBI Fab: ka=6.2e4 M^-1 s^-1, kd=1.6e-3 s^-1, KD=25 nM. This differs from Wang's 37 C EV assay and must remain a separate matched-assay candidate, not mixed with its rates.
- Table 4 parameters are an alternative apparent two-component fit; they do not identify sequential second-arm rates either.

## Glofitamab-specific support is qualitative / functional, not a rate

EMA original Columvi assessment, pp.23-24, reports higher potency of matched 2:1 than 1:1 constructs and shared CD20 variable regions with obinutuzumab, with bivalent CD20 competition. https://www.ema.europa.eu/en/documents/assessment-report/columvi-epar-public-assessment-report_en.pdf . Potency changes cannot be converted into a proportional increase in second-arm association; architecture, contact and signaling all contribute.

## Parameterization to discuss

For singly CD20-bound X1, describe conditional anchoring as X1 -> X2 at an effective rate lambda_anchor = k_on,Fab * C_eff(free surface density, spacing, reach, mobility). If k_on,Fab is per nM per day and C_eff is nM, lambda is per day. C_eff includes local accessibility; do not multiply by receptor abundance again if already incorporated. A surface-receptor-count formulation is an alternative normalization and needs a consistent derived conversion. Both arms' statistical multiplicities and reverse opening paths must be derived consistently. With CD3 also attached, do not assume the same effective anchoring geometry as for an antibody bound only to a B cell without checking.

Rhoden et al. J Biol Chem. 2016;291:11337-11347, DOI https://doi.org/10.1074/jbc.M116.714287 , provides an effective-local-antigen geometric framework for cell-surface bispecific binding, but is not a measurement of glofitamab CD20 anchoring. It can motivate a transparent assumption, not supply a validated CD20 numeric constant.

## Recommendation

Keep the historical 8.3e-9 (receptors/cell)^-1 s^-1 coefficient and its 1000-fold enhancement labeled as project assumptions; do not quietly retain them as newly sourced parameters. At the historical initial 200000 free receptors/cell, that coefficient implies lambda=0.00166/s (a 602-s waiting time if competing events are ignored), which is calculated from assumptions rather than measured. It will also change as receptors become occupied.

Do not adopt an apparent whole-IgG off-rate as a microscopic bond-breaking rate while separately modeling rebinding, or infer anchoring from a cell-binding EC50 divided by a Fab KD. Those operations confound avidity/assays.

After approval, compare full kinetic binding with a reduced model in which rapid within-bound-pool anchoring equilibrates while total bound-drug amount and slow escape remain dynamic. Fast rearrangement does not imply instantaneous whole-drug equilibration or instantaneous washout. Assess this over occupancy and depletion, not only at one starting receptor density.

To identify a numerical rate or defensible bound: matched monovalent/bivalent binding and washout over multiple CD20 densities and antibody concentrations, with competition conditions. Prefer direct glofitamab data; use obinutuzumab data as explicitly limited priors/comparators. Fit microscopic rate pairs only when identifiable; otherwise constrain a bound or an effective occupancy/retention relationship. Missing rate remains unresolved, rather than replaced with an invented point estimate.
