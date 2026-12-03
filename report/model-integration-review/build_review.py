"""Build review-only diagrams and rate-audit tables. Does not implement a model."""
from pathlib import Path
import csv, json, math, re, html, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
ROOT=Path(__file__).parent
REPO=Path('/Users/sanskriti/Documents/GitHub/modelling_antibodies')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'black','svg.fonttype':'none','pdf.fonttype':42})
S={
'EAMS':('Roche/MHRA EAMS v3 (2023), section 5.2, p.15','https://assets.publishing.service.gov.uk/media/64a528c2c531eb001364fe6d/Treatment_Protocol_for_HCPs_Glofitamab.pdf'),
'EMA25':('EMA Columvi II-0005 assessment (2025), Table 4, p.23','https://www.ema.europa.eu/en/documents/variation-report/columvi-epar-h-c-005751-ii-0005-assessment-report-variation_en.pdf'),
'FDA':('FDA COLUMVI label (June 2023), sections 2, 5.1, 12.2--12.3','https://www.accessdata.fda.gov/drugsatfda_docs/label/2023/761309s000lbl.pdf'),
'H20':('Hosseini et al. (2020), Supplementary Table 2; Human/DLBCL column','https://doi.org/10.1038/s41540-020-00145-7'),
'L25':('Li et al. (2025), Supplementary Tables 1--2 and Methods','https://doi.org/10.1038/s41540-025-00544-8'),
'LEF':('Lefevre et al. (2025), Table 1; preclinical anti-HER2 TCE','https://doi.org/10.3389/fimmu.2024.1463915'),
'PAT':('Roche US20260347471A1 (2026), Example 7, Table 10; SPR methods','https://patents.justia.com/patent/20260347471'),
'BAC':('Bacac et al. (2018), primary cell-binding and pretreatment experiments','https://doi.org/10.1158/1078-0432.CCR-18-0455'),
'SCH':('Schropp et al. (2019), QE approximation and full TMDD model','https://doi.org/10.1002/psp4.12369'),
'RAY':('Ray et al. (2024), cell-surface BS1 model','https://doi.org/10.1371/journal.pcbi.1012157'),
'JIANG':('Jiang et al. (2018), TBE complex-based target-cell killing model','https://doi.org/10.1080/19420862.2018.1480299'),
'PROJECT':('Current project source; no independently verified fitted rate','')}
rows=[]
def add(group,param,current,published,canonical,units,status,src,location,decision):
 title,url=S[src]; rows.append(dict(group=group,parameter=param,current_implementation=current,published_or_candidate=published,canonical_value=canonical,canonical_units=units,evidence_status=status,source_id=src,source=title,url=url,locator=location,decision=decision))
# Rates are compared on a day basis; historical and prospective values stay distinct.
for p,c,u in [('CL','0.602','L/day'),('Vc','3.33','L'),('Vp','2.18','L'),('CL_timevarying_initial','0.396','L/day')]:
 add('PK',p,c,c,c,u,'Human population-PK estimate','EAMS','section 5.2','Historical coherent PK set; descriptive time-varying clearance is not a measured cell-depletion rate.')
add('PK','k_des','1/1.56 = 0.641026 /day','0.445 /day','0.445','1/day','Human population-PK estimate','EAMS','section 5.2','Correct decay-rate interpretation after approval; tau=1/k_des=2.24719 days; t_half=1.55763 days. Do not double-count explicit target-mediated loss.')
add('PK','Q','0.459 L/day','Not verified in the historical PK source','unresolved','L/day','Unresolved historical provenance','EAMS','section 5.2','Do not attribute 0.459 to this source. New tissue exchange rates require fitting.')
for p,v,u in [('CL','0.633','L/day'),('Vc','3.34','L'),('Vp','2.35','L'),('Q','0.562','L/day'),('k_des','1.50','1/day')]:
 add('Alternative PK set',p,'not implemented',v,v,u,'Human population-PK estimate; updated population','EMA25','Table 4','Keep this coherent set separate from 2023 estimates; it includes combination-era data and covariates.')
for p,v,u in [('Vc','3.126','L'),('Vp','12.1','L'),('CL','0.240','L/day'),('Q','0.432','L/day')]:
 add('Alternative QSP PK set',p,'not implemented',v,v,u,'Model-fitted glofitamab PK','L25','Supplementary Table 2','Alternative published model, not directly interchangeable with regulatory two-compartment estimates.')
add('PK','molecular_mass','197000','197000','197000','g/mol','Drug property','FDA','description / section 11','Use nM = (ng/mL)/197; mg to nmol = mg*1e6/197000.')
# Existing binding rates: audited rather than falsely upgraded to measured values.
for p,c,pub,val,u,decision in [
 ('k_on_CD20','1e-5 nM^-1 s^-1','No matched glofitamab microscopic rate verified','0.864','nM^-1 day^-1','Project assumption; retain full kinetics until a supported range and slow-mode test exist.'),
 ('k_off_CD20','1e-5 s^-1','No matched microscopic rate verified','0.864','1/day','Dissociation half-life 19.254 h; not automatically fast relative to CRS.'),
 ('k_on_CD3','1e-5 nM^-1 s^-1','Project assumption','0.864','nM^-1 day^-1','Legacy detailed model; compare with assay-specific patent candidate below.'),
 ('k_off_CD3','3e-4 s^-1','Project assumption','25.92','1/day','Legacy half-life 38.508 min, not a measured glofitamab rate.'),
 ('k_on_CD20_second','8.3e-9 (receptors/cell)^-1 s^-1','Project multiplier 1000 times BS1 conversion factor','0.00071712','(receptors/cell)^-1 day^-1','Not transferable across normal B cells, tumors, or cell-cell contacts without geometry/contact calibration.'),
 ('k_on_CD3_trans','8.3e-10 (receptors/cell)^-1 s^-1','Project multiplier 100 times BS1 conversion factor','0.000071712','(receptors/cell)^-1 day^-1','Cell-contact-dependent encounter rate, not a universal molecular on-rate.'),
 ('CD20_per_Bcell','200000 detailed; 250000 other module','Cell-line/patient-specific measurement required','unresolved','receptors/cell','Separate normal and malignant expression distributions; do not use receptor counts as B-cell counts.'),
 ('CD3_per_Tcell','100000 detailed; 124000 other module','Assay/population-specific expression required','unresolved','receptors/cell','Normalize CD3 per T cell and total T-cell abundance separately.')]:
 add('Binding audit',p,c,pub,val,u,'Project assumption / unresolved transfer','PROJECT','appendix tables and model sources',decision)
add('Binding evidence','CD20_cell_binding_EC50','4.8 nM labeled KD','4.8 nM on primary human B cells','4.8','nM','Cell-binding EC50; not microscopic KD','BAC','cell-binding assay; original assay needed for kinetic fitting','Do not calculate koff from this EC50; bivalency, receptor density and assay conditions matter.')
add('Binding evidence','CD3_KD_candidate','30 nM detailed; 100 nM TMDD','5 nM','5','nM','Primary patent assay; not peer-reviewed','PAT','Example 7 Table 10; 25 C SPR, recombinant CD3 epsilon/delta','Candidate sensitivity case only; cannot silently replace legacy values or transfer to 37 C cell-cell synapses.')
koff=math.log(2)/230; kon=koff/5
add('Binding evidence','CD3_koff_candidate','3e-4 s^-1 detailed; 1 /day TMDD','t_half=230 s',f'{koff*86400:.8g}','1/day','Derived from patent dissociation half-life','PAT','Table 10; koff=ln(2)/230','About 260.382 /day (3.833 min half-life); plausible fast CD3 branch, conditional on assay relevance.')
add('Binding evidence','CD3_kon_candidate','1e-5 nM^-1 s^-1 detailed','koff/KD',f'{kon*86400:.8g}','nM^-1 day^-1','Derived jointly from same patent assay','PAT','Table 10; KD=5 nM and half-life=230 s','About 52.076 /nM/day; not inferred from EC50. Keep as candidate rather than accepted parameter.')
for p,v in [('k_on_CD20','0.1'),('k_off_CD20','0.48'),('k_on_CD3','0.01'),('k_off_CD3','1')]:
 add('Legacy TMDD binding',p,v,'No matching measured glofitamab kinetics verified',v,'nM^-1 day^-1' if 'on' in p else '1/day','Project assumption','PROJECT','glofitamab_pk_tmdd.py','These differ from the detailed model; do not mix the two sets.')
for p,v in [('k_int_CD20','0.15'),('k_int_CD3','0.1'),('k_int_bridge','0.3')]:
 add('Internalization',p,v,'No corresponding glofitamab rate verified',v,'1/day','Project assumption','SCH','Framework only, not a source of these numeric values','Need arm/state-specific loss estimates or sensitivity ranges; internalization is not cell death.')
# Cell and cytokine dynamics recovered from the original supplementary table.
for p,v,loc,note in [
 ('k_B_apoptosis','0.02','row 25','Literature-informed model estimate; normal B-cell half-life 34.66 days.'),
 ('k_B_kill_max','275.189','row 26','Estimated maximal coefficient; multiplied by drug, effector/target and compartment factors. Not the observed population depletion rate.'),
 ('f_B_kill_tissue','0.1','row 27','Dimensionless tissue multiplier, estimated range 0.005--0.4.'),
 ('k_B_homeostatic_proliferation','0.05','row 28','Estimated 0.01--0.06 /day; recovery law and marrow supply must be specified.'),
 ('k_T_transition','9.828','row 31','Estimated 5--10 /day; activation is gated, so this is not a standalone activation time.'),
 ('f_T_deactivation','0.005','row 32','Dimensionless modifier; preserve original equation rather than treating as a rate.'),
 ('k_T_activated_apoptosis','0.061','row 34','Estimated 0.0203--0.183 /day.'),
 ('k_T_activated_proliferation','2.106','row 35','Estimated 0.702--6.318 /day; do not use without original proliferation/splitting law.'),
 ('k_T_resting_traffic','0.045','row 37','Estimated 0.01--0.09 /day; tissue return requires partition and volume factors.'),
 ('k_T_activated_traffic','0.123','row 30','Estimated 0.1--0.369 /day.'),
 ('k_T_postactivated_recovery','0.001','row 41','Estimated 0.001--0.1 /day; weakly identified, sensitivity required.'),
 ('r_malignant','0.025','row 76','DLBCL model growth rate; doubling time 27.73 days. Patient-specific fitting needed.')]:
 u='dimensionless' if p.startswith('f_') else '1/day'
 add('Cell dynamics candidates',p,'not implemented',v,v,u,'Published model estimate; transfer needs validation','H20','Supplementary Table 2 '+loc,note)
for p,v,unit,loc,note in [
 ('B_blood_baseline','500','cells/uL','row45, DLBCL=500000 cells/mL','Reference virtual patient, not a measured baseline for our subject; blood volume 5 L is physiological blood, not Vc.'),
 ('T_blood_baseline','500','cells/uL','row44, DLBCL=500000 cells/mL','Resting CD8 cells, not all CD3-positive T cells; do not equate without a fraction/mapping.'),
 ('B_tumor_density','3.25e9','cells/mL','row71','Model-specific tumor packing density, not a universal measured value.'),
 ('tumor_volume_initial','49.6','mL','row72','Virtual patient estimate; patient-specific tumor burden should replace it.'),
 ('IL6_half_life','20','min','row79','Fixed in published model; effective cytokine decline also depends on ongoing production.'),
 ('IL6_clearance_rate',str(math.log(2)*72),'1/day','row79, derived','Derived ln(2)/(20/1440)=49.9066 /day; candidate rather than a measured human glofitamab elimination rate.'),
 ('k_IL6_production','14','pg/day','row77, DLBCL column','Preserve original activated-cell and volume normalization; not directly the existing pg/mL/day baseline source.')]:
 add('Cell / cytokine candidates',p,'not implemented',v,v,unit,'Published model assumption / estimate','H20','Supplementary Table 2 '+loc,note)
for p,v,u,loc,note in [
 ('B_to_T_activation_EC50','0.98','dimensionless','Supplementary Table 1','Fitted to in vitro cytotoxicity; not directly a bridge EC50.'),
 ('drug_activation_EC50','0.41/197','nM','Supplementary Table 1; 0.41 ng/mL','Converted value 0.00208122 nM. Functional concentration EC50, not KD.'),
 ('drug_killing_EC50','0.0001/197','nM','Supplementary Table 1; 0.0001 ng/mL','Converted value 5.07614e-7 nM. Highly model-dependent fitted potency; do not substitute into microscopic binding.'),
 ('tumor_growth_scenario','0.03','1/day','Figure 1 / Methods','Prototypical 23-day doubling time; distinct from Hosseini 0.025 /day.'),
 ('tumor_growth_sensitivity','0.00001--0.15','1/day','Supplementary Table 6','Explored virtual cohort range, not a confidence interval for one patient.')]:
 value={'0.41/197':f'{.41/197:.8g}','0.0001/197':f'{.0001/197:.8g}'}.get(v,v)
 add('Glofitamab QSP comparators',p,'not implemented',v,value,u,'Glofitamab model fit / scenario','L25',loc,note)
add('Cytokine comparator','k_IL6_clearance','6 /day','0.41 /hour','9.84','1/day','Preclinical model rate; species/context differ','LEF','Table 1','Half-life 1.69 h. Compare to 20-min QSP assumption; no single human glofitamab rate established here.')
for p,v,u,note in [
 ('k_activation','3','1/day','Project choice; no independently documented fit found. Refit using the new bridge driver.'),
 ('k_deactivation','1.5','1/day','Project choice; retain explicit time dynamics.'),
 ('k_IL6_clearance','6','1/day','Project assumption; half-life 2.773 h, not independently verified human measurement.'),
 ('k_TNF_clearance','8','1/day','Project assumption; half-life 2.079 h.'),
 ('k_temperature_tracking','4','1/day','Project phenomenological rate; no verified direct source in Lefevre or Stolwijk for this scalar value.'),
 ('k_temperature_relaxation','0.5','1/day','Project phenomenological rate; combined thermal time constant=1/(4+0.5)=5.333 h.'),
 ('alpha_temperature_IL6','0.35','degrees C','Project phenomenological sensitivity; calibrate fever traces. Lefevre does not supply this temperature equation.')]:
 add('Downstream legacy audit',p,v,'No independently verified fitted value',v,u,'Project assumption','PROJECT','glofitamab_crs_model.py / glofitamab_thermoregulation.py',note)
for p,u,note,src in [
 ('normal_B_marrow_supply','cells/day','Fit supply and maturation/recovery together; do not copy CD20 synthesis as cell production.','H20'),
 ('obinutuzumab_kill_normal_and_malignant','1/day','Need separate drug exposure/occupancy and population-specific depletion. Current 90 percent CD20 reduction is not a measured universal cell loss.','BAC'),
 ('Q_normal_tissue_and_Q_tumor','L/day','Unknown in expanded physical model. Do not allocate historical Q arbitrarily or reuse Vp as anatomical tissue volume.','EAMS'),
 ('CD20_and_CD3_surface_turnover','1/day','Distinguish per-cell antigen turnover from whole-cell death; current synthesis/degradation values are project assumptions.','PROJECT'),
 ('bridge_activation_and_killing_thresholds','bridges/cell or nM','Fit after choosing bridge normalization; drug-concentration EC50 values are comparators only.','JIANG'),
 ('cytokine_release_per_active_cell','pg/cell/day','Local blood, normal-tissue and tumor contributions must be fitted/normalized; primary T-cell/myeloid amplification can be lumped initially.','H20'),
 ('CRS_probability_mapping','dimensionless','Recalibrate to clinical incidence after coupling; fever alone cannot determine ASTCT grade.','FDA')]:
 add('Required unresolved parameters',p,'absent / proxy only','unresolved','unresolved',u,'Needs identification / fitting',src,'integration design',note)
with (ROOT/'parameter_audit.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(ROOT/'parameter_audit.json').write_text(json.dumps(rows,indent=2))
# Update existing table metadata only. Historical implemented values remain identifiable.
original=(REPO/'report/appendix_tables.tex').read_text()
(ROOT/'appendix_tables.before.tex').write_text(original)
new=original.replace('Glofitaimab','Glofitamab')
new=new.replace('Obinutuzumab-derived high-affinity binding','Project assumption; no matched microscopic measurement verified')
new=new.replace('Standard mAb association rate','Project assumption; generic association rate')
new=new.replace('Engineered low-affinity to limit systemic CRS','Project assumption; not a verified glofitamab microscopic affinity')
new=new.replace('Standard lymphoma cell expression','Project assumption; cell-specific expression required')
new=new.replace('Standard peripheral T-cell expression','Project assumption; cell-specific expression required')
new=new.replace('In vitro - Flow cytometry binding assay & Bacac','Cell-binding EC50; not microscopic $K_D$ & Bacac')
new=new.replace('$K_{D,\\mathrm{CD20}}$ & 4.8','$EC_{50,\\mathrm{CD20\\ binding}}$ & 4.8')
new=new.replace('CD20 binding affinity (on B cells)','Cell-binding potency on primary human B cells')
new=new.replace('Adapted from \\cite{ref19} & \\cite{ref19}','Project assumption; numeric affinity not verified in cited paper & \\cite{ref19} (context only)')
new=new.replace('Adapted from \\cite{ref19} and \\cite{ref20}','Project assumption; cited papers provide framework/context')
new=new.replace('Derived from $K_{D,\\mathrm{CD20}}$','Derived from assumed affinity and on-rate; 4.8 nM cell-binding EC50 is not a microscopic $K_D$')
new=new.replace('Derived from $K_{D,\\mathrm{CD3}}$','Derived from assumed affinity and on-rate')
new=new.replace('Assumed - Standard Hill coefficient','Project assumption; empirical Hill shape')
new=new.replace('Standard cooperativity','Not a measured cooperativity coefficient')
new=new.replace('Clinical - Population PK modeling','Human population-PK estimate')
new=new.replace('Initial TMDD clearance (CD20-mediated)','Initial empirical time-varying clearance')
new=new.replace('Initial time-varying clearance','Initial time-varying clearance')
new=new.replace('Compare decay half-life in \\cite{ref21}; see note below','Current code value; source reports $k_{\\mathrm{des}}\\simeq0.445$ day$^{-1}$, $t_{1/2}=1.56$ days \\cite{ref21}')
new=new.replace('Assumed - Literature standard','Project assumption; expression varies by B-cell type')
new=new.replace('In vitro - Human','Literature context; numeric match not verified')
new=new.replace('Computational - Model-calibrated to clinical timing','Project tuning; independent fit not documented')
new=new.replace('Computational - Model-calibrated to clinical incidence','Project tuning; independent fit not documented')
new=new.replace('Computational - Model-calibrated','Project tuning; independent fit not documented')
new=new.replace('Clinical - range and model calibrated','Project tuning; fitted dataset not documented')
new=new.replace('Tuned to clinical CRS onset','Project timing target: clinical CRS onset')
new=new.replace('CRS clinical data range','Project amplitude choice; no matched fit documented')
new=new.replace('Fatigue grade distribution & 85/14/1.4\\% (G1/G2/G3) & >95\\% Grade 1 & Clinical - Human & \\cite{ref22}',
 'Fatigue incidence / severe fatigue & 20\\% overall; 1.4\\% grade 3--4 & Previous grade-distribution comparison not independently validated & Human clinical label & \\cite{ref22}')
new=new.replace('that discrepancy and the source of $Q=0.459$ L/day remain unresolved. Model values are unchanged.', 'the source supports $k_{\\mathrm{des}}\\simeq0.445$ day$^{-1}$ and a time constant of approximately 2.247 days. The historical code value and $Q=0.459$ L/day are unchanged; the source of $Q$ remains unverified.')
new += '\n% Parameter evidence audit only; simulation code and report prose unchanged.\n\\input{model-integration-review/parameter_audit_tables.tex}\n'
(ROOT/'appendix_tables.tex').write_text(new)
# Source-linked LaTeX audit tables, safe under pdfLaTeX and XeLaTeX.
def esc(s):
 return ''.join({'&':r'\&','%':r'\%','_':r'\_\allowbreak{}','#':r'\#','$':r'\$','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}'}.get(c,c) for c in str(s))
groups=list(dict.fromkeys(r['group'] for r in rows)); parts=[]
for g in groups:
 parts.append(r'\clearpage\begin{landscape}\begingroup\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.2}')
 parts.append(r'\begin{longtable}{>{\raggedright\arraybackslash}p{.12\linewidth}>{\raggedright\arraybackslash}p{.12\linewidth}>{\raggedright\arraybackslash}p{.13\linewidth}>{\raggedright\arraybackslash}p{.09\linewidth}>{\raggedright\arraybackslash}p{.17\linewidth}>{\raggedright\arraybackslash}p{.22\linewidth}}')
 parts.append('\\caption{Parameter evidence audit: '+esc(g)+' (review; model implementation unchanged)}\\\\')
 head=r'\toprule Parameter & Current code & Published / candidate & Common units & Evidence / source & Interpretation \\\midrule'
 parts += [head,r'\endfirsthead',head,r'\endhead',r'\bottomrule\endfoot']
 for r in (record for record in rows if record['group']==g):
  evidence=esc(r['evidence_status'])+r'\newline '+esc(r['source_id'])+': '+esc(r['locator'])
  parts.append(' & '.join([esc(r['parameter']),esc(r['current_implementation']),esc(r['published_or_candidate'])+r'\newline Canonical: '+esc(r['canonical_value']),esc(r['canonical_units']),evidence,esc(r['decision'])])+r' \\')
 parts += [r'\end{longtable}\endgroup\end{landscape}']
parts.append(r'\clearpage\begingroup\small\begin{longtable}{p{.12\linewidth}p{.80\linewidth}}\caption{Sources for the parameter evidence audit}\\\toprule ID & Source \\\midrule\endhead')
for k,(title,url) in S.items():parts.append(esc(k)+' & '+esc(title)+(r'\newline\url{'+url+'}' if url else '')+r' \\')
parts.append(r'\bottomrule\end{longtable}\endgroup')
(ROOT/'parameter_audit_tables.tex').write_text('\n'.join(parts))
# Reaction register: explicit chemical arrows and distinct informational links.
flux=[]
def F(i,site,rxn,law,unit,note):flux.append(dict(id=i,site=site,reaction=rxn,proposed_flux=law,units=unit,note=note))
F('P1','blood','IV -> D_C','u_G(t)','nmol/day','Finite infusion, not instantaneous bolus; protocol uses one day-based clock.')
F('P2','blood','D_C -> eliminated','CL_lin*D_C','nmol/day','Retain only non-target loss compatible with re-estimated PK; no automatic additive historical CL_T.')
F('P3','blood <-> normal tissue','D_C <-> D_N','Q_N*(D_C-D_N/K_N)','nmol/day','One signed flux; subtract from C and add to N. Q_N, K_N need fitting.')
F('P4','blood <-> tumor','D_C <-> D_M','Q_M*(D_C-D_M/K_M)','nmol/day','Do not reuse historical Vp as tumor volume; use common amount bookkeeping.')
F('O1','blood','IV -> O_C','u_O(t)','nmol/day','Obinutuzumab has its own exposure; transport and non-target elimination mirror P2--P4 with separate parameters.')
F('O2','each site','O + CD20 <-> O:CD20','k_on,O*O*R20 - k_off,O*OR20','nM/day','Competes for free CD20 with glofitamab. Bivalent obinutuzumab occupancy needs its own validated approximation.')
F('O4','blood','O_C -> eliminated','CL_O*O_C','nmol/day','Separate obinutuzumab clearance; cannot borrow glofitamab clearance.')
F('O5','blood <-> normal tissue','O_C <-> O_N','Q_O,N*(O_C-O_N/K_O,N)','nmol/day','Separate obinutuzumab exchange.')
F('O6','blood <-> tumor','O_C <-> O_M','Q_O,M*(O_C-O_M/K_O,M)','nmol/day','Separate obinutuzumab exchange.')
F('O3','each site/population','B_normal / B_malignant -> dead','h_O,j(occupancy)*B_j','cells/day','Separate depletion hazard by population; not T-cell-dependent. Bound antigen/drug removed consistently.')
chem=[('R1','D + R20_j <-> X1_j','k1+*D*R20_j - k1-*X1_j'),('R2','X1_j + R20_j <-> X2_j','k2+*X1_j*R20_j - k2-*X2_j'),('R3','D + R3 <-> Y','k3+*D*R3 - k3-*Y'),('R4','X1_j + R3 <-> S_j','k4+*X1_j*R3 - k4-*S_j'),('R5','Y + R20_j <-> S_j','k5+*Y*R20_j - k5-*S_j'),('R6','X2_j + R3 <-> L_j','k6+*X2_j*R3 - k6-*L_j'),('R7','S_j + R20_j <-> L_j','k7+*S_j*R20_j - k7-*L_j')]
for i,rxn,law in chem:F(i,'each site; j=normal or malignant',rxn,law,'nM/day','Y and free R3 are shared across B-cell populations. Cis vs trans effective rates and multiplicity must be derived; identical-arm factors must obey cycle balance. Concentrations refer to common site reference volume.')
F('R8','each bound state','complex -> internalized/degraded','k_int,state*complex','nmol/day','Multiply concentration rate by site volume. Restore only receptors that actually recycle; do not restore consumed cell targets.')
F('B1','marrow -> blood','precursors -> B_normal,C','s_B(t)','cells/day','Lumped precursor supply, distinct from CD20 surface synthesis; CD20-negative precursors not targets.')
F('B2','normal tissue/blood','B_normal -> daughter cells','r_homeo,j(B)*B_normal,j','cells/day','Homeostatic recovery chosen to reproduce baseline and recovery data; no malignant conversion.')
F('B3','normal tissue/blood','B_normal -> dead','d_B*B_normal','cells/day','Physiological turnover, separate from drug-mediated killing.')
F('B4','blood <-> normal tissue','B_normal,C <-> B_normal,N','k_CN*B_C - k_NC*B_N','cells/day','Trafficking conserves cell count; organ-specific volume/partition normalization required.')
F('B5','tumor','B_malignant -> daughter cells','r_M*B_malignant','cells/day','Baseline exponential model for review; logistic law only if supported by data.')
F('B6','each site/population','B_j -> dead by T cells','h_G,j(S_j,L_j,E_A,E_P)*B_j','cells/day','Bridge-conditioned hazard; finite effector capacity. Same effector pool cannot independently kill unlimited normal and malignant cells.')
F('T1','each site','E_R -> E_A','a_i(bridges)*E_R','cells/day','Activation is a signaling transition; bridge not consumed by signaling.')
F('T2','each site','E_A -> E_P','d_AP*E_A','cells/day','Post-activated/desensitized state; killing competence must be specified and fitted separately from cytokine competence.')
F('T3','each site','E_P -> E_R','d_PR*E_P','cells/day','Recovery; slow process retained dynamically.')
F('T4','each site','E_A -> E_R','d_AR*E_A','cells/day','Direct deactivation branch; keep only if identifiable.')
F('T5','each site','source / proliferation / apoptosis','s_E; r_E*E_A; d_E,state*E_state','cells/day','Separate birth/death from trafficking and antigen turnover.')
F('T6','blood <-> tissue/tumor','E_state,C <-> E_state,N/M','k_out,state*E_C - k_return,state*E_site','cells/day','For each resting/activated/post-activated state; same count leaving one site enters the other.')
F('C1','each site','source -> IL6 / TNF','p_cyt,i(E_A,bridges,available targets)','pg/day','Phenomenological local production including lumped myeloid amplification; IL6 and TNF require separate parameters.')
F('C2','tissue/tumor -> blood','cytokine tissue <-> blood','Q_cyt,i*(cyt_i-cyt_C/K_cyt,i)','pg/day','Use explicit transport or a justified rapid-mixing reduction, not both.')
F('C3','each cytokine pool','IL6 / TNF -> cleared','k_cyt,i*A_cyt,i','pg/day','Clearance times are not the observed total cytokine-episode duration.')
F('H1','signal','blood IL6 -> hypothalamic setpoint','T_set=T_base+alpha*ln(max(IL6/IL6_base,1))','degrees C','Existing phenomenological relation, not established by Lefevre; requires validation.')
F('H2','thermal state','setpoint -> body temperature','dT_body/dt=k_track*(T_set-T_body)-k_relax*(T_body-T_base)','degrees C/day','Baseline-preserving scalar thermal model; does not explicitly model T_room. Any environmental model needs heat capacity and basal heat production.')
F('C4','derived output','cytokine / clinical covariates -> CRS risk','calibrated probability mapping','probability','No ASTCT grade determined from temperature alone. Legacy peak-complex logistic model requires recalibration.')
F('F1','optional retained output','immune/cytokine burden -> fatigue -> recovery','current phenomenological fatigue law, recalibrated','score/day','Downstream observation layer; not evidence of clinical fatigue mechanism. No feedback to binding assumed.')
with (ROOT/'reaction_flux_register.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(flux[0]));w.writeheader();w.writerows(flux)
# Drawing helpers. Square boxes, black type, ample dedicated arrow lanes.
COL={'drug':'#0072B2','normal':'#009E73','tumor':'#D55E00','binding':'#8856A7','cyt':'#C78B00','gray':'#505050'}
FILL={'drug':'#E5F1F8','normal':'#E7F5EF','tumor':'#FCEDE5','binding':'#EFE8F6','cyt':'#FFF4D9','gray':'#F3F3F3'}
texts=[]
def mathlabels(s):
 pairs={'B_N,C':r'$B_{N,C}$','B_N,N':r'$B_{N,N}$','B_M':r'$B_M$','E_C':r'$E_C$','E_N':r'$E_N$','E_M':r'$E_M$','D_C':r'$D_C$','O_C':r'$O_C$','A_O,N':r'$A_{O,N}$','A_O,M':r'$A_{O,M}$','A_N':r'$A_N$','A_M':r'$A_M$','E_R':r'$E_R$','E_A':r'$E_A$','E_P':r'$E_P$','X1_j':r'$X_{1,j}$','X2_j':r'$X_{2,j}$','CD20_j':r'CD20$_j$','S_j':r'$S_j$','L_j':r'$L_j$','J_j':r'$J_j$','w_S':r'$w_S$','w_L':r'$w_L$','T_body':r'$T_{\mathrm{body}}$','u_G(t)':r'$u_G(t)$'}
 for a,b in pairs.items():s=s.replace(a,b)
 return s
def canvas(w=20,h=12):
 fig,ax=plt.subplots(figsize=(w,h));ax.set_xlim(0,w);ax.set_ylim(0,h);ax.axis('off');fig.subplots_adjust(0.02,0.02,.98,.98);return fig,ax

def box(ax,x,y,w,h,title,body='',kind='drug',fs=12):
 ax.add_patch(Rectangle((x,y),w,h,facecolor=FILL[kind],edgecolor=COL[kind],lw=1.6,zorder=3))
 texts.append(ax.text(x+w/2,y+h-.28,mathlabels(title),ha='center',va='top',fontsize=fs+1,fontweight='bold',zorder=4))
 if body:texts.append(ax.text(x+w/2,y+h-.77,mathlabels(body),ha='center',va='top',fontsize=fs,linespacing=1.55,zorder=4))

def arrow(ax,a,b,label='',color='black',style='-',rad=0,offset=(0,0),both=False):
 ar=FancyArrowPatch(a,b,arrowstyle='<->' if both else '-|>',mutation_scale=15,lw=1.5,color=color,linestyle=style,connectionstyle=f'arc3,rad={rad}',zorder=2);ax.add_patch(ar)
 if label:
  mx=(a[0]+b[0])/2+offset[0];my=(a[1]+b[1])/2+offset[1]
  texts.append(ax.text(mx,my,mathlabels(label),ha='center',va='center',fontsize=10.5,color='black',bbox=dict(facecolor='white',edgecolor='none',pad=2),zorder=5))
 return ar

def save(fig,name,pdf):
 fig.savefig(ROOT/(name+'.svg'));fig.savefig(ROOT/(name+'.png'),dpi=130);fig.savefig(ROOT/(name+'.pdf'));pdf.savefig(fig);plt.close(fig)
with PdfPages(ROOT/'compartment_reaction_review.pdf') as pdf:
 fig,ax=canvas(20,13)
 box(ax,.4,10.8,4.0,1.7,'Glofitamab infusion','P1: finite infusion u_G(t)\nSame day-based protocol clock',fs=11)
 box(ax,7.1,10.8,5.8,1.7,'Central blood / plasma','Free drug D_C and separate O_C\nP2 / O4: non-target clearance',fs=11)
 arrow(ax,(4.4,11.65),(7.1,11.65),'P1',offset=(0,.35))
 box(ax,15.6,10.8,4,1.7,'Obinutuzumab','O1: pretreatment exposure\nO2 occupancy; O3 depletion',kind='gray',fs=11)
 arrow(ax,(15.6,11.65),(12.9,11.65),'O1',offset=(0,.35))
 sites=[(.4,'Blood cells','Normal B cells: B_N,C\nShared T-cell pool: E_C\nLocal binding R1-R8\nActivation T1-T5; killing B6', 'normal'),(7.1,'Normal lymphoid tissue','Drug amounts A_N, A_O,N\nNormal B cells B_N,N; T cells E_N\nSupply / turnover B1-B4\nLocal binding and killing','normal'),(13.8,'Tumor','Drug amounts A_M, A_O,M\nMalignant B cells B_M; T cells E_M\nGrowth B5; killing B6\nLocal binding R1-R8','tumor')]
 for x,t,b,k in sites:box(ax,x,5.7,5.8,3.0,t,b,kind=k,fs=11)
 arrow(ax,(8.0,10.8),(3.4,8.7),'same-site exposure',color=COL['drug'],style='--',offset=(-.8,.1))
 arrow(ax,(10,10.8),(10,8.7),'P3 / O5: exchange',color=COL['drug'],both=True,offset=(.1,0))
 arrow(ax,(12,10.8),(16.7,8.7),'P4 / O6: exchange',color=COL['drug'],both=True,offset=(.75,.1))
 arrow(ax,(6.2,7.0),(7.1,7.0),'B4, T6',both=True,offset=(0,-.4))
 # Tumor T-cell traffic routed in a separate lane below the cell boxes.
 ax.plot([3.3,3.3,16.7,16.7],[5.7,5.0,5.0,5.7],color='black',lw=1.4,zorder=1)
 arrow(ax,(16.7,5.0),(16.7,5.7));arrow(ax,(3.3,5),(3.3,5.7))
 ax.text(10,5.0,'T6: blood–tumor T-cell trafficking',ha='center',va='center',fontsize=10.5,bbox=dict(fc='white',ec='none',pad=3))
 box(ax,.4,1.5,5.8,2.0,'Cell-load outputs','Normal = B_N,C + B_N,N\nMalignant = B_M; total = normal + malignant',kind='normal',fs=10.5)
 box(ax,7.1,1.5,5.8,2.0,'Cytokine pools','C1: local IL-6 and TNF production\nC2: transport; C3: clearance',kind='cyt',fs=11)
 box(ax,13.8,1.5,5.8,2.0,'Temperature / toxicity outputs','H1: hypothalamic setpoint → H2: T_body\nC4: calibrated CRS risk; F1: fatigue',kind='cyt',fs=10.5)
 for x in [3.3,10,16.7]:
  arrow(ax,(x,5.7),(10,3.5),'C1–C2' if x==10 else '',color=COL['cyt'],style='--',offset=(.8,0))
 arrow(ax,(12.9,2.5),(13.8,2.5),'H1',color=COL['cyt'],offset=(0,.4))
 ax.text(10,.65,'Solid arrows: transport or population flux. Dashed arrows: production / signaling links.\nNormal tissue and tumor have distinct drug amounts, local binding, cell counts, and effective volumes; new transport parameters require fitting.',ha='center',va='center',fontsize=10.5,linespacing=1.5)
 save(fig,'01_compartments',pdf)
 # Chemical state graph, shared Y across populations, 7 reversible routes.
 fig,ax=canvas(20,12)
 nodes={'D':(1,8.6),'X1':(7.5,8.6),'X2':(14,8.6),'Y':(1,4.0),'S':(7.5,4.0),'L':(14,4.0)}
 titles={'D':'Free glofitamab D','X1':'X1_j: one CD20 bound','X2':'X2_j: two CD20 bound','Y':'Y: CD3-bound drug','S':'S_j: one-CD20 bridge','L':'L_j: two-CD20 bridge'}
 bodies={'D':'One shared free-drug pool\nwithin each physical site','X1':'Consumes 1 drug + 1 CD20_j','X2':'Consumes 1 drug + 2 CD20_j','Y':'One shared Y pool across\nnormal and malignant targets','S':'1 drug + 1 CD20_j + 1 CD3','L':'1 drug + 2 CD20_j + 1 CD3'}
 for n,(x,y) in nodes.items():box(ax,x,y,5,1.65,titles[n],bodies[n],kind='binding' if n!='D' else 'drug',fs=11)
 arrow(ax,(6,9.42),(7.5,9.42),'R1: + CD20_j',both=True,offset=(0,.55))
 arrow(ax,(12.5,9.42),(14,9.42),'R2: + CD20_j',both=True,offset=(0,.55))
 arrow(ax,(3.5,8.6),(3.5,5.65),'R3: + CD3',both=True,offset=(-1.0,0))
 arrow(ax,(10,8.6),(10,5.65),'R4: + CD3',both=True,offset=(-1,0))
 arrow(ax,(16.5,8.6),(16.5,5.65),'R6: + CD3',both=True,offset=(1,0))
 arrow(ax,(6,4.82),(7.5,4.82),'R5: + CD20_j',both=True,offset=(0,-.55))
 arrow(ax,(12.5,4.82),(14,4.82),'R7: + CD20_j',both=True,offset=(0,-.55))
 # A separate lower lane for outputs avoids chemical-arrow crossings.
 box(ax,6.2,.7,7.6,1.55,'Productive bridging signal','J_j = w_S S_j + w_L L_j; weights / normalization require fitting',kind='normal',fs=10.5)
 arrow(ax,(10,4),(10,2.25),'S_j contribution',style='--',color=COL['normal'],offset=(-1.3,.1))
 arrow(ax,(16.5,4),(13.8,1.8),'L_j contribution',style='--',color=COL['normal'],offset=(.5,.1))
 ax.text(10,11.25,'Repeat CD20-bearing states for normal and malignant B cells in their local sites; never duplicate free CD3 or CD3-only Y.',ha='center',fontsize=11)
 ax.text(5.2,2.8,'R8: state-specific internalization / cell loss\nDrug and receptor fate require accounting.',ha='center',fontsize=10.5,bbox=dict(fc='white',ec='none',pad=3))
 ax.text(10,.15,'Every double arrow is forward association AND reverse dissociation. Cis CD20 anchoring and trans cell bridging need distinct effective rates and arm multiplicities.',ha='center',fontsize=10)
 save(fig,'02_binding_reactions',pdf)
 # Slow cell and temperature state transitions.
 fig,ax=canvas(20,12)
 box(ax,.6,8.9,4.5,1.8,'Resting T cells E_R','T1: bridge-dependent activation',kind='normal',fs=11)
 box(ax,7.7,8.9,4.5,1.8,'Activated T cells E_A','Proliferation / apoptosis T5\nCytokine production C1',kind='normal',fs=11)
 box(ax,14.8,8.9,4.5,1.8,'Post-activated T cells E_P','T3: recovery; apoptosis T5\nKilling competence to fit',kind='normal',fs=11)
 arrow(ax,(5.1,9.8),(7.7,9.8),'T1',offset=(0,.4))
 arrow(ax,(12.2,9.8),(14.8,9.8),'T2',offset=(0,.4))
 ax.plot([17,17,2.8,2.8],[10.7,11.45,11.45,10.7],lw=1.4,color='black');arrow(ax,(2.8,11.45),(2.8,10.7));ax.text(10,11.45,'T3 recovery to resting',ha='center',va='center',bbox=dict(fc='white',ec='none',pad=3),fontsize=10.5)
 ax.plot([8.4,8.4,4.5,4.5],[8.9,8.35,8.35,8.9],color='black',lw=1.4)
 arrow(ax,(4.5,8.35),(4.5,8.9));ax.text(6.3,8.0,'T4 direct deactivation',ha='center',fontsize=10.5)
 box(ax,.6,4.9,5.2,2.0,'Normal B cells','B1 supply; B2 homeostatic recovery\nB3 turnover; B4 traffic',kind='normal',fs=11)
 box(ax,7.7,4.9,4.5,2.0,'Cell depletion','B6: bridge + T-cell killing\nO3: obinutuzumab depletion',kind='tumor',fs=10.5)
 box(ax,14.1,4.9,5.2,2.0,'Malignant B cells','B5: tumor proliferation\nNo normal-B source term',kind='tumor',fs=11)
 arrow(ax,(5.8,5.9),(7.7,5.9),'B6 / O3',offset=(0,.4));arrow(ax,(14.1,5.9),(12.2,5.9),'B6 / O3',offset=(0,.4))
 arrow(ax,(10,8.9),(10,6.9),'killing competence',style='--',color=COL['normal'],offset=(1.5,0))
 box(ax,.6,.9,5.2,2.0,'Local cytokines → blood','C1 production; C2 transport\nC3 IL-6 / TNF clearance',kind='cyt',fs=11)
 box(ax,7.7,.9,4.5,2.0,'Hypothalamic setpoint','H1: IL-6-dependent shift\nPhenomenological; refit',kind='cyt',fs=11)
 box(ax,14.1,.9,5.2,2.0,'Body temperature','H2: tracking + baseline relaxation\nFever ≠ ASTCT CRS grade',kind='cyt',fs=10.5)
 arrow(ax,(5.8,1.9),(7.7,1.9),'H1',style='--',color=COL['cyt'],offset=(0,.4));arrow(ax,(12.2,1.9),(14.1,1.9),'H2',style='--',color=COL['cyt'],offset=(0,.4))
 # Cytokine production routing down the left outside the B-cell boxes.
 ax.plot([7.7,.2,.2,3.2],[9.25,7.55,3.7,3.7],lw=1.4,ls='--',color=COL['cyt']);arrow(ax,(3.2,3.7),(3.2,2.9),style='--',color=COL['cyt']);ax.text(3.0,7.55,'C1: activation-dependent cytokine production',ha='left',fontsize=10.5,bbox=dict(fc='white',ec='none',pad=2))
 ax.text(10,4.0,'Cell loss changes available CD20 and cell-bound complexes. T-cell transitions change the shared CD3 pool and effector capacity.\nInternalization, cell death, proliferation, and traffic are distinct fluxes; none can be represented by constant receptor synthesis alone.',ha='center',va='center',fontsize=10.5,linespacing=1.6)
 ax.text(10,.18,'Repeat the T-cell cycle locally in blood, normal tissue and tumor, coupled by state-specific trafficking T6. Killing and cytokine release need separate response laws.',ha='center',fontsize=10)
 save(fig,'03_cell_and_thermal_fluxes',pdf)
# Time scales: half-lives are NOT entire-system relaxation times.
times=[('Legacy detailed CD20 off',.864,'project assumption'),('Legacy detailed CD3 off',25.92,'project assumption'),('Patent CD3 off',koff*86400,'assay candidate, 25 C'),('Legacy TMDD CD20 off',.48,'project assumption'),('Legacy TMDD CD3 off',1.,'project assumption'),('IL6 clearance, Hosseini',math.log(2)*72,'published fixed assumption'),('IL6 clearance, Lefevre',9.84,'preclinical comparator'),('IL6 clearance, project',6.,'project assumption'),('Normal B apoptosis',.02,'QSP estimated'),('Tumor growth, Hosseini',.025,'QSP scenario; doubling time'),('Temperature linear relaxation',4.5,'project effective rate; time constant also relevant')]
with (ROOT/'timescale_audit.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['process','rate_per_day','half_life_or_doubling_hours','time_constant_hours','evidence']);
 for n,k,e in times:w.writerow([n,k,math.log(2)/k*24,24/k,e])
(ROOT/'sources.json').write_text(json.dumps(S,indent=2))
manifest={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((REPO/'glofitamab_model').glob('*.py'))+list((REPO/'timecourse_reconstruction').glob('*.py'))+[REPO/'report/report.tex',REPO/'report/references.tex']}
(ROOT/'protected_files_before.json').write_text(json.dumps(manifest,indent=2))
# HTML reading surface.
css='body{font:16px/1.55 system-ui;margin:36px auto;max-width:1500px;color:#000;padding:0 24px}h1{font-size:28px}h2{margin-top:40px}img{width:100%;border:1px solid #ddd}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;border:1px solid #ddd;vertical-align:top}th{text-align:left;background:#eef4f7}a{color:#00629b}.status{padding:14px;background:#fff4d9}code{font-size:14px}'
H=['<!doctype html><meta charset="utf-8"><title>Glofitamab integration review</title><style>'+css+'</style><h1>Glofitamab integration: design for approval</h1><p class="status">Review only. Simulation code, report prose, and current results are unchanged. Table corrections distinguish historical implementation from newly recovered evidence.</p>']
H+=['<p><a href="compartment_reaction_review.pdf">Download the three-page vector diagram</a> · <a href="parameter_audit.csv">Rate audit</a> · <a href="reaction_flux_register.csv">Full reaction/flux register</a> · <a href="design_notes.md">Design decisions and open parameters</a></p>']
for n,t,c in [('01_compartments','1. Compartments and exchanged quantities','Proposed physical compartments. Normal lymphoid organs are lumped for the initial design; tumor remains separate. Expanded drug transport needs re-estimation and cannot inherit apparent peripheral volume as an anatomical volume.'),('02_binding_reactions','2. Complete 2:1 binding reaction network','R1–R7 are reversible chemical reactions. R8 is state-specific internalization or loss. Normal and malignant targets share available free drug, CD3 and CD3-only bound drug within each site.'),('03_cell_and_thermal_fluxes','3. Cell populations, cytokines, and temperature','Separate killing, cytokine production, cell turnover, and T-cell adaptation. All flux IDs are defined in the downloadable register.')]:
 H+=['<h2>'+t+'</h2><img src="'+n+'.svg"><p>'+c+'</p><p><a href="'+n+'.svg">SVG</a> · <a href="'+n+'.png">PNG</a> · <a href="'+n+'.pdf">PDF</a></p>']
H+=['<h2>Time-scale audit</h2><p>All kinetic rates use days internally. Half-life ln(2)/k and time constant 1/k are different quantities. Neither alone proves quasi-equilibrium of a coupled binding network.</p><table><tr><th>Process</th><th>Rate /day</th><th>Half-life / doubling time</th><th>Evidence</th></tr>']
for n,k,e in times:H.append(f'<tr><td>{html.escape(n)}</td><td>{k:.6g}</td><td>{math.log(2)/k*24:.4g} h</td><td>{html.escape(e)}</td></tr>')
H+=['</table><h2>Source-linked parameter audit</h2><p>Candidate values below are evidence for discussion, not adopted model parameters. Unresolved entries remain explicitly unresolved.</p>']
for g in groups:
 H+=['<h3>'+html.escape(g)+'</h3><table><tr><th>Parameter</th><th>Current implementation</th><th>Published / candidate</th><th>Common-unit value</th><th>Evidence and source</th><th>Decision / limits</th></tr>']
 for r in (record for record in rows if record['group']==g):
  source=html.escape(r['source'])+'; '+html.escape(r['locator']);source='<a href="'+r['url']+'">'+source+'</a>' if r['url'] else source
  H.append('<tr>'+''.join('<td>'+html.escape(r[k])+'</td>' for k in ['parameter','current_implementation','published_or_candidate'])+'<td>'+html.escape(r['canonical_value']+' '+r['canonical_units'])+'</td><td>'+html.escape(r['evidence_status'])+'<br>'+source+'</td><td>'+html.escape(r['decision'])+'</td></tr>')
 H+=['</table>']
H+=['<h2>Reaction / flux register</h2><table><tr><th>ID</th><th>Site</th><th>Reaction</th><th>Proposed flux</th><th>Units</th><th>Accounting / limits</th></tr>']
for r in flux:H.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in r.values())+'</tr>')
H+=['</table>'];(ROOT/'index.html').write_text('\n'.join(H))
print(f'Built {len(rows)} parameter records, {len(flux)} flux records and three vector diagrams.')
