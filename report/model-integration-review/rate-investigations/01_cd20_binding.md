# First missing item: microscopic CD20 association and dissociation

Status: no code, active parameter set, report prose, or report equations changed. A literature proxy was found; no direct matched glofitamab arm-rate measurement was established by this search.

## Best matched candidate

Wang X, Phan MM, Sun Y, Koerber JT, Ho H, Chen Y, Yang J. Development of an SPR-based binding assay for characterization of anti-CD20 antibodies to CD20 expressed on extracellular vesicles. Analytical Biochemistry. 2022;646:114635. https://doi.org/10.1016/j.ab.2022.114635 . PMID 35278435.

Table 1: monovalent obinutuzumab Fab, CD20-expressing extracellular vesicles, SPR at 37 C. Association rate (3.5 +/- 0.1)*10^5 M^-1 s^-1; dissociation rate (2.2 +/- 0.01)*10^-2 s^-1; reported KD 62 +/- 3 nM. Means/SD from four runs. Converted values: 30.24 nM^-1 day^-1 and 1900.8 day^-1. Calculated dissociation half-life 31.51 s.

Table 3: Interaction Map analysis gives Fab association (3.5 +/- 0.3)*10^5 M^-1 s^-1, dissociation (3.9 +/- 0.1)*10^-2 s^-1, reported KD 114 +/- 14 nM. Converted dissociation 3369.6/day; calculated half-life 17.77 s. This is an alternative analysis in the same paper, not an independent biological uncertainty interval. Do not average the two fits or mix one fit's rate with the other fit's affinity.

The original paper was checked in a readable full-text rehosting, including Tables 1 and 3 and the 37 C assay description: https://www.scribd.com/document/828166056/Artigo-de-Revisao-EFP . The page's automatic title/summary was not used as scientific evidence. Publisher access returned 403/429. Metadata cross-checked against Europe PMC/PubMed. Numerical transcription remains worth checking against the typeset publisher PDF before final parameter adoption.

## Why this can be considered, and its limits

EMA's original Columvi assessment describes glofitamab and obinutuzumab as sharing the CD20-binding variable regions and competing bivalently: https://www.ema.europa.eu/en/documents/assessment-report/columvi-epar-public-assessment-report_en.pdf , p.24. This supports testing a Fab-derived single-arm proxy, not identifying the complete antibodies' apparent binding kinetics.

Intact IgG in Wang Table 3 has heterogeneous apparent binding, including a slow component with koff 1.3e-4/s (calculated half-life about 89 min) and KD about 0.3 nM. That apparent component is NOT the microscopic off-rate of each CD20 arm. Assigning it to each arm in a model that also explicitly represents bivalent rebinding risks counting avidity twice.

A separate fragment-format comparator is Tadokoro et al. Protein Science 2024;33:e5084, Table 3, https://pmc.ncbi.nlm.nih.gov/articles/PMC11201803/ . Obinutuzumab scFv has kon 1.6e4 M^-1 s^-1, koff 2.7e-2/s, KD 1700 nM. Different construct/assay: do not mix this on-rate with Fab off-rates. It illustrates why variable-region identity does not establish format-invariant kinetics.

## Consequence for the model and time-scale decision

The existing detailed model's koff=1e-5/s (19.25-h half-life) was an assumption, not a measured glofitamab rate. The Fab proxy implies much faster single-arm dissociation. However, whole-molecule residence can be prolonged by second-arm anchoring, rebinding, receptor density, and cell geometry. Fast single-arm kinetics make a binding quasi-equilibrium reduction plausible to test; they do not prove the complete 2:1 network is fast.

Recommendation for discussion: Table 1 as a labeled initial single-arm proxy; Table 3 Fab result as an alternative-analysis sensitivity case. Validate the complete bivalent model against intact-antibody binding/retention. Keep second-CD20 anchoring/rebinding and intercellular contact parameters unresolved. No numerical value has been adopted in simulation or paper tables.

Next missing item: second-CD20 association / effective local concentration controlling bivalent anchoring and rebinding.
