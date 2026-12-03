"""Render proposed compartment diagram only. Does not implement simulation equations."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle,FancyArrowPatch
from matplotlib.path import Path as MP
P=Path(__file__).parent
BLUE='#173F70'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':15,'svg.fonttype':'none','pdf.fonttype':42,'text.color':'black'})
fig,ax=plt.subplots(figsize=(24,13.4));fig.subplots_adjust(.015,.02,.985,.98)
ax.set_xlim(-.2,37.2);ax.set_ylim(-1.0,20.8);ax.set_aspect('equal');ax.axis('off')
def txt(x,y,s,fs=15,blue=False,ha='center',va='center'):
 return ax.text(x,y,s,fontsize=fs,color=BLUE if blue else 'black',ha=ha,va=va,zorder=8,bbox=dict(fc='white',ec='none',pad=2))
def circ(x,y,r,s,fs=15):
 ax.add_patch(Circle((x,y),r,fc='white',ec='black',lw=1.5,zorder=5));txt(x,y,s,fs)
def arr(a,b,label='',pos=None,dash=False,both=False,bar=False,controls=None,fs=16):
 opts=dict(arrowstyle='-[' if bar else ('<->' if both else '-|>'),mutation_scale=13,lw=1.35,color='black',linestyle=(0,(4,4)) if dash else '-',zorder=3)
 if controls:
  patch=FancyArrowPatch(path=MP([a,*controls,b],[MP.MOVETO,MP.CURVE4,MP.CURVE4,MP.CURVE4]),**opts)
 else:patch=FancyArrowPatch(a,b,**opts)
 ax.add_patch(patch)
 if label:txt(*(pos if pos else ((a[0]+b[0])/2,(a[1]+b[1])/2+.35)),label,fs,blue=label.startswith('$'))
# Three distinct local networks; no central pool of receptors is implied.
xs=[5,14,23]
for x,idx,name,bname in [(5,'C','Blood /\nplasma','Normal B\n'+r'$B_{N,C}$'),(14,'N','Normal\ntissue','Normal B\n'+r'$B_{N,N}$'),(23,'M','Tumor','Malignant\nB cells\n'+r'$B_M$')]:
 circ(x,3.1,1.3,name)
 txt(x,1.35,rf'$D_{idx},\ O_{idx}$',17,True)
 bx=x-1.35;tx=x+1.35
 circ(bx,8,1.0,bname,12 if idx=='M' else 14)
 circ(tx,8,.8,'T cells\n'+rf'$E_{idx}$',14)
 ax.add_patch(Rectangle((x-1.7,11.2),3.4,1.7,fc='white',ec='black',lw=1.5,zorder=5))
 txt(x,12.25,'2:1 binding',16)
 txt(x,11.65,'CD20 competition',12)
 circ(x,16,1.15,'Activated T\n'+rf'$E_{{A,{idx}}}$',14)
 # Local drug supply (both drugs), and site-specific target availability.
 arr((x+1.0,3.9),(x+1.7,12),rf'$D_{idx},O_{idx}$',pos=(x+3.0,6),dash=True,controls=[(x+3.6,4.6),(x+3.8,11.1)])
 arr((bx,9),(x-.65,11.2),rf'$R_{{20,{idx}}}^{{\mathrm{{tot}}}}$',pos=(x-1.7,10.25),dash=True)
 arr((tx,8.8),(x+.65,11.2),rf'$R_{{3,{idx}}}^{{\mathrm{{tot}}}}$',pos=(x+1.75,10.25),dash=True)
 arr((x,12.9),(x,14.85),r'$f_{\mathrm{act}}(S,L)$',pos=(x+1.3,13.8),dash=True)
 # Independent obinutuzumab depletion from local occupancy; never through T activation.
 arr((x-1.7,11.6),(bx-.95,8.35),rf'$h_{{O,{idx}}}$',pos=(x-2.8,9.45),dash=True,bar=True,controls=[(x-3.05,11),(x-3.05,8.9)])
 # Killing requires BOTH productive bridges and competent T cells.
 gate=(x-3.4,13.5)
 arr((x-1.0,15.45),gate,dash=True,controls=[(x-2.0,15.0),(x-3.4,14.6)])
 arr((x-1.7,12.5),gate,r'$S,L$',pos=(x-2.65,12.55),dash=True,controls=[(x-2.3,12.5),(x-3.4,12.7)],fs=14)
 ax.add_patch(Circle(gate,.055,fc='black',ec='black',zorder=5))
 arr(gate,(bx-.65,8.78),rf'$h_{{G,{idx}}}$',pos=(x-4.0,11.7),dash=True,bar=True,controls=[(x-4.1,12),(x-4.1,9.7)])
 # Bound-drug/complex loss is distinct from whole-cell depletion.
 arr((x,11.2),(x,9.9),r'$k_{\mathrm{int}}$',pos=(x,9.5),fs=13)
 # Local cytokine sources sum into the systemic IL6 pool in a dedicated upper lane.
 arr((x,17.15),(x,19.05),dash=True)
 if idx in ['C','N']:
  arr((bx-.65,7.23),(bx-1.55,6.45),rf'$d_B B_{{N,{idx}}}$',pos=(bx-1.6,5.95),fs=14)
 else:
  th=np.deg2rad(np.linspace(-55,220,100));pts=np.column_stack((bx-1.5+.40*np.cos(th),7.25+.40*np.sin(th)))
  ax.add_patch(FancyArrowPatch(path=MP(pts,[MP.MOVETO]+[MP.LINETO]*99),arrowstyle='-|>',mutation_scale=12,lw=1.35,color='black',zorder=4))
  txt(bx-1.7,6.3,r'$r_M B_M$',16,True)
  txt(bx-1.7,5.8,'proliferation',11)
# Physiological normal-B supply is placed into the blood population.
arr((.15,8),(2.65,8),r'$s_B$',pos=(1.25,8.5))
# Explicit drug inputs; local binding does not create B cells.
arr((.15,3.55),(3.76,3.55),'glofitamab',pos=(1.6,4.05),fs=13)
arr((.15,2.6),(3.79,2.6),'obinutuzumab',pos=(1.65,2.07),fs=13)
arr((5,1.8),(5,.45),r'$CL_D,CL_O$',pos=(6.65,.75),fs=15)
# Drug exchange is separate from cell traffic.
arr((6.3,3.1),(12.7,3.1),r'$Q_{D,N},Q_{O,N}$',pos=(9.5,3.65),both=True)
arr((5.8,2.05),(22.2,2.05),r'$Q_{D,M},Q_{O,M}$',pos=(14,.5),both=True,controls=[(9,.15),(19,.15)])
# Named traffic ports keep long inter-site cell paths from crossing local reactions.
# These symbols are the same populations already shown in the three local branches.
txt(33.0,2.8,'Cell traffic',12)
for y,left,right in [(2.05,r'$B_{N,C}$',r'$B_{N,N}$'),(1.15,r'$E_C$',r'$E_N$'),(.25,r'$E_C$',r'$E_M$')]:
 txt(29.8,y,left,14,True);txt(35.9,y,right,14,True)
 arr((30.65,y),(35.1,y),both=True)
# Shared cytokine / fever pathway; killing and CRS remain separate outcomes.
ax.plot([5,31],[19.05,19.05],color='black',lw=1.35,ls=(0,(4,4)),zorder=2)
for x in xs:ax.add_patch(Circle((x,19.05),.04,fc='black',ec='black',zorder=4))
txt(18,19.65,r'$\sum_i p_{\mathrm{IL6},i\to C}$',19,True)
arr((31,19.05),(31,17.15),dash=True)
circ(31,16,1.15,'Blood\nIL-6',16)
arr((32.15,16),(35.4,16),r'$k_{\mathrm{IL6}}$',pos=(33.8,16.55),fs=18)
circ(31,10.7,1.2,'Setpoint\n'+r'$T_{\mathrm{hypo}}$',16)
arr((31,14.85),(31,11.9),'setpoint shift',pos=(32.2,13.4),dash=True,fs=13)
circ(31,4.5,1.3,'Body\ntemperature',14)
arr((31,9.5),(31,5.8),r'$k_{\mathrm{track}}$',pos=(32.3,7.6),fs=18)
arr((32.3,4.5),(35.7,4.5),r'$k_{\mathrm{relax}}$',pos=(34,5.05),fs=18)
circ(35.1,12.2,.9,'CRS\nrisk',14)
arr((32,15.4),(34.7,13.0),dash=True)
txt(35.1,10.7,'calibrated\nmapping',11)
txt(35.1,14.6,'clinical\ncovariates',11)
arr((35.1,14.0),(35.1,13.1),dash=True)
# A brief notation key replaces repeated explanatory paragraphs inside compartments.
txt(18.5,20.5,'C: blood     N: normal tissue     M: tumor',13)
txt(18.5,-.45,'D: glofitamab   O: obinutuzumab   E: local T-cell pool   S/L: one-/two-CD20 bridges',12)
for ext in ['svg','pdf','png']:fig.savefig(P/('01_compartments.'+ext),dpi=150)
plt.close(fig)
print('Rendered connected local-compartment diagram.')
