from pathlib import Path
import subprocess
p=Path(__file__).parent
subprocess.run([__import__('sys').executable,str(p/'draw_simple_compartments.py')],check=True)
f=p/'appendix_tables.tex';s=f.read_text().replace('\\input{model-integration-review/parameter_audit_tables.tex}','% Prospective audit remains separate pending approval.');f.write_text(s)
f=p/'parameter_audit_tables.tex';s=f.read_text().replace('receptors/cell','receptors/\\allowbreak{}cell');f.write_text(s)
subprocess.run(['pdfunite',str(p/'01_compartments.pdf'),str(p/'02_binding_reactions.pdf'),str(p/'03_cell_and_thermal_fluxes.pdf'),str(p/'combined-latest.pdf')],check=True)
(p/'combined-latest.pdf').replace(p/'compartment_reaction_review.pdf')
with (p/'rate_audit.build.log').open('w') as log:subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','rate_audit.tex'],cwd=p,stdout=log,stderr=subprocess.STDOUT,check=True)
