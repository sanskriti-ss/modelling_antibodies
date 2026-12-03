# Glofitamab coupling design for approval

Status: design and parameter-evidence audit only. No simulation implementation, report narrative, or regenerated scientific results have been changed. The SVG/PNG/PDF drawings are a proposed model, not a description of what the existing code already does.

## 1. Common time and amount conventions

Use days internally for the entire system, with t=0 at the start of obinutuzumab pretreatment. Glofitamab starts at day 7 (clinical C1D8), next step at day 14, first full dose at day 21, then every 21 days for the specified regimen. Retain finite infusion durations and their boundaries. A four-hour binding experiment is a separate validation protocol on the same day-based equations, not a different rate system.

Conversions: s^-1 to day^-1 multiply by 86400; h^-1 to day^-1 multiply by 24. For a bimolecular rate, convert both the time and concentration units. M^-1 s^-1 to nM^-1 day^-1 multiply by 86400*1e-9. For 197000 g/mol glofitamab, 1 ng/mL = 1/197 nM. Half-life is ln(2)/k; exponential time constant is 1/k. Rates per receptor/cell cannot be converted to nM rates with time conversion alone.

Use antibody amounts (nmol) for physical transport and clearance. Site free concentration = free antibody amount / compatible accessible volume. For a receptor count q per cell and N living cells in an accessible volume V litres, total receptor concentration is q*N/(N_A*V)*1e9 nM. Physiological blood volume, apparent central PK volume, and accessible binding volume must not be silently identified. For CD3, specify which T-cell populations express the modeled accessible receptor pool; a CD8-cell count is not all CD3-positive cells.

## 2. Physical compartments in the proposed diagram

- Central blood/plasma, with normal circulating B cells and a shared T-cell population. Malignant circulating cells are initially omitted for a tissue-based lymphoma scenario; include a separate blood malignant population only if the chosen disease/data require it.
- Normal lymphoid tissue, initially a lumped bone-marrow/spleen/lymph-node compartment, with normal B cells and T cells. Marrow precursor supply is lumped explicitly; CD20-negative precursors are not counted as CD20-positive therapeutic targets.
- Tumor, with malignant B cells and infiltrating T cells. Normal B cells inside tumor are omitted in this minimal proposal; that is an explicit simplification, not an assertion about real tissue composition.

Each has a local drug exposure and binding network. Drug, cell and cytokine transport are different fluxes with different units. Blood/tissue trafficking conserves cell counts. Tissue lumping reduces parameter count but loses organ-specific depletion; separate BM/spleen/LN if organ-resolved data are to be fitted. The sum of physiological cell counts is not a sum of concentrations.

IMPORTANT: replacing a generic peripheral PK compartment with explicit normal-tissue and tumor exchange changes the PK model. Historical Vp=2.18 L is an apparent distribution volume, not a measured lymphoid or tumor volume. Q_normal and Q_tumor are not identified by historical Q alone. The expanded transport model must be fit to exposure data and benchmarked against the historical two-compartment PK. A rapid tissue-partition reduction (as in Hosseini) is an alternative for discussion, but needs consistent free/bound-drug accounting and cannot be added on top of an existing peripheral amount without checking for double counting.

## 3. Complete binding network and conservation

D is free glofitamab; X1_j has one CD20; X2_j has two CD20; Y has CD3 only; S_j has one CD20 plus CD3; L_j has two CD20 plus CD3. j denotes a normal or malignant target population present in that physical site. CD3 and Y are shared resources, not duplicated for each B-cell population.

Seven reversible reactions R1--R7 are shown on the second diagram and defined in the flux register. They include both entry orders (CD20 first or CD3 first), second-CD20 anchoring, and the two routes to the doubly anchored bridge. R8 covers state-specific internalization/catabolism. Effective cis and trans association constants need cell-surface geometry/contact factors. The second CD20 must be on the same B cell in this minimal topology; B-to-B bridging is excluded.

The diagram uses lumped occupancy states, not separate labels for two equivalent CD20 arms. The approved mathematical derivation must include the correct statistical factors and verify detailed balance on both closed binding cycles. Do not multiply all on-rates by two indiscriminately. Do not fit seven unconstrained equilibrium constants that violate cycle closure.

For each population, CD20 used = X1_j + 2*X2_j + S_j + 2*L_j, plus obinutuzumab-bound CD20. CD3 used = Y + sum_j(S_j+L_j), plus any separately modeled internalized receptor pool. Drug used = free D + Y + sum_j(X1_j+X2_j+S_j+L_j), summed as amounts across sites. Obinutuzumab has a separate drug balance. Its O2 occupancy step is a lumped occupancy approximation in this first review drawing; if bivalent occupancy is explicit, split it into O+R20 <-> Z1 and Z1+R20 <-> Z2 with the corresponding arm multiplicities and a separate cell-killing law. This choice must be settled before implementing competition. Cell death removes the dead cell's surface receptor pool and its bound complexes; drug recycling versus degradation must be specified. Receptor internalization is not itself B-cell killing. On target-B-cell death, a surviving T cell does not vanish: the fate of its bridge-bound CD3 (release/recycling versus internalization) must be accounted for separately from lost B-cell CD20. If tumor volume changes with cell count, derive concentrations from amounts and include volume changes consistently rather than integrating concentration equations without dilution terms.

## 4. Normal and malignant cell populations

Normal B cells have marrow supply, homeostatic recovery, background loss, trafficking and two drug-mediated depletion mechanisms. Malignant B cells have a separately parameterized proliferation law and depletion; they do not inherit normal-cell homeostasis. Obinutuzumab and glofitamab depletion are not the same mechanism. Explicit obinutuzumab occupancy competes for CD20 and its depletion need not require T cells.

Total normal B load = blood normal count + tissue normal count. Tumor load = malignant-cell count, optionally mapped to tumor volume with a specified packing-density model. Total modeled mature CD20-positive B load = normal + malignant. This is not a claim to represent all B-lineage stages or all human tissues. Circulating B-cell count is a separate observable. Avoid mapping all cells/uL changes to tumor shrinkage.

A T-cell-dependent kill hazard must vanish when no relevant drug bridge or no competent effector cells are present. Sharing one finite effector population requires a capacity/competition law when both target classes are present. Choose/fit killing and cytokine competence separately for activated and post-activated T cells. Hosseini/Li and Lefevre use different adaptation constructions; their coefficients cannot be mixed without specifying a single set of equations.

## 5. Activation, cytokines, temperature, and CRS

A candidate bridge driver is J_j=w_S*S_j+w_L*L_j with explicit units and normalization; neither weight is established by the current figures. A per-target-cell normalization and an aggregate bridge concentration have different dose/cell-count dependence. Specify the choice before fitting activation and killing. Functional drug EC50 values in Li's Table S1 are useful whole-response comparators, not microscopic binding KD values and not direct bridge-response thresholds.

Use dynamic resting, activated and post-activated/desensitized T-cell states, with proliferation, death and trafficking. Production of IL-6 and TNF is driven by an explicitly defined local activated-cell/bridge signal; a phenomenological source may lump the contribution of myeloid amplification initially. It is not a mechanistic model of macrophages unless those states are added and calibrated. Use either explicit cytokine transport or a justified rapid-mixing reduction.

The current scalar temperature response can be retained provisionally, using T_base as its relaxation reference so basal temperature is stationary. The current report equation uses T_room in one place whereas the implemented scalar model uses T_base; no report prose/equation correction has been made in this task. Lefevre's paper does not provide the project's logarithmic IL-6-to-temperature equation or scalar rates. Those are assumptions needing data. A true ambient-temperature heat-balance model would require basal heat generation, heat capacity, and heat transfer, rather than simply replacing T_base by T_room.

The existing peak-complex CRS logistic mapping has no verified calibration for the new bridge definition. Recalibrate it separately; temperature-only output is fever severity, not ASTCT CRS grade. Fatigue remains an optional empirical downstream output with its existing assumptions exposed; it does not calibrate binding.

## 6. Fast versus slow: provisional decisions

Do NOT assume all binding steady-state because dissociation sounds fast. Current detailed-model CD20 dissociation half-life is about 19.25 h; current detailed CD3 half-life is 38.51 min. The legacy TMDD off-rates imply 34.66 h (CD20) and 16.64 h (CD3). A 2026 Roche patent reports a CD3 SPR half-life of 230 s and KD=5 nM at 25 C; this is useful assay-specific primary evidence, not peer-reviewed confirmation for 37 C cell contacts. The corresponding derived off-rate is about 260.38/day and on-rate 52.08/nM/day. CD20 microscopic rates remain unresolved. Do not take the cell-binding EC50 of 4.8 nM as KD.

For a simple association at fixed free ligand, tau_relax is approximately 1/(kon*D+koff), not 1/koff alone. In the 2:1 network, use the slow nonconserved eigenmodes of the fast binding Jacobian across relevant drug concentrations, receptor densities, and cell depletion states. Near washout or scarce targets, a mode can become slow even if another branch is fast.

- Quasi-equilibrium (QE): reversible binding must relax much faster than changing exposure, internalization, cell loss, T-cell signaling and cytokine production; on/off dominate the slow sinks. Receptors and cell counts may still vary slowly. Do not impose a constant receptor pool.
- Quasi-steady-state (QSS): association can balance dissociation PLUS internalization/loss. For an isolated simple complex, Kss=(koff+kint)/kon, not KD. Coupled multivalent QSS requires solving the coupled balances, not applying that scalar identity independently to every edge.
- Hybrid candidate: retain slow CD20 anchoring and cell dynamics explicitly; reduce only well-supported rapid CD3/rebinding modes. No reduction is approved yet.
- Do not equate 'quasi-steady at each time' with a time-independent whole-body steady state.

Before accepting a reduction, compare the full kinetic and reduced versions after approval over infusion starts/stops, low concentrations, high receptor density, washout, pretreatment and target depletion. Proposed review tolerances: <=5 percent difference in peak productive bridge, bridge AUC, normal/tumor depletion and peak IL-6, and <=0.1 C temperature difference; examine timing separately. These are proposed engineering tolerances, not clinical standards. Resolve initial boundary layers rather than forcing an instantaneous physical jump into the interpretation of early CRS.

IL-6 clearance is also uncertain: Hosseini fixes a 20-min half-life (49.91/day), Lefevre uses 0.41/h (9.84/day) in a preclinical model, and our project uses 6/day. These are not contradictory human measurements of one parameter; they reflect different model assumptions and experimental contexts. Preserve dynamic cytokines for onset/offset until release-rate timing and clearance are identifiable.

## 7. Approval decisions before implementation

1. Physical compartments: approve central blood, lumped normal lymphoid tissue, and tumor, or choose organ-resolved tissues. Normal/malignant loads remain separate either way.
2. Start with full stiff binding dynamics; test a CD3-only or wider algebraic reduction once the remaining CD20/contact parameters have defensible ranges. The literature does not justify universal instantaneous binding today.
3. Treat Hosseini cell dynamics as priors/comparators, Li's glofitamab functional response fits as calibration targets/comparators, and the patent CD3 kinetics as a labeled sensitivity candidate. Do not adopt all published numbers into one incompatible hybrid.
4. Fit/identify missing normal/tumor expression, contact geometry, drug exchange, pretreatment depletion and bridge-response mappings. Where data cannot identify individual rates, report uncertainty and simpler alternatives rather than a spurious best fit.
5. Fit stepwise: PK and pretreatment/B-cell measurements; binding and killing/activation assays; cell/T-cell time courses; cytokines; fever. Reserve independent observations for validation.

Only after approval: derive and implement amount-conserving equations, test conservation/nonnegativity/zero-drug and zero-target limits, reproduce source experiments where possible, test time-scale reductions, then regenerate the clinical-protocol comparisons. Existing result figures are not updated now. The report narrative is left to the user.
