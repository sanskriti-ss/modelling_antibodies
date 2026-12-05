REFERENCE AND CITATION AUDIT — 29 November 2026

Scope: report.tex, appendix_tables.tex, references.tex. No model code or numerical
model parameters changed. Publication metadata checked against publisher-deposited
Crossref records; regulatory documents and the NASA catalogue checked directly.

Changes:
- Merged duplicate Lefèvre references ref18/ref1; all uses now cite ref1.
- Completed and standardized all 23 journal/abstract records with DOI links,
  author initials, journal, year, volume/issue and pages/article identifiers.
- Fixed Schropp et al.: CPT Pharmacometrics & Systems Pharmacology 8(3):177–187,
  DOI 10.1002/psp4.12369, rather than the previous incorrect journal/pages.
- Fixed Carson/Baltgalvis's truncated DOI to 10.1097/JES.0b013e3181f44f11.
- Used issue publication years (2025) for Radtke and Valtis, rather than online-first
  years paired with later volume/page details. Marked Mian as a conference abstract.
- Replaced unidentified “Gibiansky et al. 2023” glofitamab placeholder with the actual
  EAMS regulatory protocol supporting CL, central/peripheral volumes and initial
  time-varying clearance. The FDA review's Gibiansky reference concerns obinutuzumab.
- Corrected first-dose CRS, later-dose CRS and onset source pointers to FDA label
  section 5.1; kept Dickinson's 2022 paper as the clinical trial reference.
- Restricted the Ng/Bauer attribution to quasi-equilibrium binding; cited Schropp
  for the TMDD framework and the regulatory protocol for systemic PK context.
- Added the missing Stolwijk (1971) NASA report citation to the temperature figure.
- Corrected Nishimoto's name in the parameter table (the cited paper is single-author).
- Marked internalization and IL-6 degradation values as project assumptions rather
  than implying their numerical values were extracted from the background papers.

Unresolved parameter provenance (explicitly not certified by this citation cleanup):
- Q = 0.459 L/day: exact source not verified; table source cell now says so.
- 1.56 days: EAMS describes a clearance-decay half-life; code/table use it as an
  exponential time constant. The discrepancy is noted; model value unchanged.
- Fatigue 85/14/1.4% conditional grade distribution is not established by the FDA
  label. Label reports 20% all-grade and 1.4% grade 3–4 fatigue in all patients.
  Added clarification and identified thresholds as project assumptions.
- Exact CD20/CD3 copies per cell, affinity-versus-EC50 interpretation, and all
  remaining model-specific rates require a separate parameter provenance audit.
- This audit verifies source identities and citation links; it does not validate
  the complete mechanistic model, every direct quotation, or all biological claims.

Files:
- citation-map.json: each citation occurrence, context, key, and current number.
- numbering-map.json: original reference numbers to current numbers.
- crossref-metadata.json: deposited metadata for each journal/abstract source.

Regulatory sources:
https://assets.publishing.service.gov.uk/media/64a528c2c531eb001364fe6d/Treatment_Protocol_for_HCPs_Glofitamab.pdf
https://www.accessdata.fda.gov/drugsatfda_docs/label/2023/761309s000lbl.pdf
https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/761309Orig1s000MultidisciplineR.pdf
https://ntrs.nasa.gov/citations/19710023925
