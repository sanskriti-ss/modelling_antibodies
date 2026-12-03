"""Review diagram only; no simulation code."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.path import Path as MPath
from PIL import Image
P=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':19,'svg.fonttype':'none','pdf.fonttype':42,'text.color':'black'})
fig,ax=plt.subplots(figsize=(20,10.7));fig.subplots_adjust(.015,.025,.985,.985)
ax.set_xlim(0,25);ax.set_ylim(-.4,13);ax.set_aspect('equal');ax.axis('off')
def circle(x,y,label,r=1.3):
 ax.add_patch(Circle((x,y),r,fc='white',ec='black',lw=1.8,zorder=3));ax.text(x,y,label,ha='center',va='center',fontsize=19,zorder=4)
def arrow(a,b,label='',offset=(0,.36),dashed=False,both=False,path=None):
 kw=dict(arrowstyle='<->' if both else '-|>',mutation_scale=18,lw=1.7,color='black',linestyle=(0,(5,5)) if dashed else '-',zorder=2)
 ar=FancyArrowPatch(path=path,**kw) if path else FancyArrowPatch(a,b,**kw)
 ax.add_patch(ar)
 if label:
  is_rate=label.startswith('$')
  ax.text((a[0]+b[0])/2+offset[0],(a[1]+b[1])/2+offset[1],label,ha='center',va='center',fontsize=22 if is_rate else 16,color='#173F70' if is_rate else 'black',bbox=dict(fc='white',ec='none',pad=2),zorder=5)
# A clean causal chain, with the detailed repeated local networks in the companion figure.
ax.add_patch(Rectangle((2.55,9.25),3.1,1.6,fc='white',ec='black',lw=1.8,zorder=3))
ax.text(4.1,10.05,'2:1 binding',ha='center',va='center',fontsize=20,zorder=4)
circle(10.1,10.05,'T-cell\nactivation')
circle(16.1,10.05,'IL-6')
circle(22.1,10.05,'Setpoint\n'+r'$T_{\mathrm{hypo}}$',1.4)
circle(22.1,3.0,'Body\ntemperature',1.4)
arrow((5.65,10.05),(8.8,10.05),r'$f_{\mathrm{act}}(S,L)$',dashed=True,offset=(0,.6))
arrow((11.4,10.05),(14.8,10.05),r'$p_{\mathrm{IL6}}$',dashed=True,offset=(0,.6))
arrow((17.4,10.05),(20.7,10.05),'setpoint shift',dashed=True,offset=(0,.6))
arrow((22.1,8.65),(22.1,4.4),r'$k_{\mathrm{track}}$',offset=(.85,0))
arrow((16.1,11.35),(16.1,12.4),r'$k_{\mathrm{IL6}}$',offset=(1.05,0))
arrow((23.5,3.0),(24.8,3.0),r'$k_{\mathrm{relax}}$',offset=(0,.6))
circle(19.5,7.7,'CRS\nrisk',.75)
arrow((17.02,9.13),(18.86,8.09),'',dashed=True)
# Drug compartments.
circle(4.1,3,'Blood /\nplasma')
circle(10.1,3,'Normal\ntissue')
circle(16.1,3,'Tumor')
arrow((.15,3.5),(2.87,3.5),'glofitamab',offset=(0,.38))
arrow((.15,2.5),(2.87,2.5),'obinutuzumab',offset=(0,-.45))
arrow((4.1,1.7),(4.1,.55),r'$CL/V_c$',offset=(-.8,0))
arrow((5.4,3.32),(8.8,3.32),r'$Q_N$',offset=(0,.46))
arrow((8.8,2.68),(5.4,2.68),'',offset=(0,-.3))
# Tumor exchange in a smooth lane beneath the normal-tissue compartment.
path=MPath([(4.9,1.95),(7,-.18),(13.7,-.18),(15.3,1.95)],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4])
arrow((4.9,1.95),(15.3,1.95),r'$Q_M$',offset=(0,-1.6),both=True,path=path)
arrow((4.1,4.3),(4.1,9.25),'local\nexposure',offset=(-1.05,0),dashed=True)
# Normal and malignant cell populations remain explicit but labels stay short.
dots=[(-.65,-.15),(-.2,.22),(.28,.1),(.65,-.12),(-.48,-.65),(0,-.56),(.52,-.60)]
for cx,col in [(10.1,'#009E73'),(16.1,'#D55E00')]:
 for dx,dy in dots:ax.add_patch(Circle((cx+dx,6.75+dy),.085,fc=col,ec=col,zorder=4))
ax.text(9.2,5.4,'Normal B cells',ha='right',fontsize=18)
ax.text(16.1,5.65,'Malignant B cells',ha='center',va='top',fontsize=18,bbox=dict(fc='white',ec='none',pad=4),zorder=5)
# Local target exposure / response links.
arrow((10.1,4.3),(10.1,5.95),'',dashed=True)
target_path=MPath([(15.1,3.9),(13.6,4.8),(14.3,6.1),(15.3,6.15)],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4])
arrow((15.1,3.9),(15.3,6.15),'',dashed=True,path=target_path)
arrow((10.1,8.75),(10.1,7.15),r'$h_{G,N}$',dashed=True,offset=(-.7,0))
arrow((11.13,9.25),(15.45,7.15),r'$h_{G,M}$',dashed=True,offset=(.15,.4))
arrow((6.8,6.5),(9.15,6.5),r'$s_B$',offset=(0,.45))
arrow((11.0,6.5),(12.8,6.5),r'$d_{B,N}$',offset=(0,-.5))
# Self-replication of existing malignant cells, not an external cell supply.
import numpy as np
theta=np.deg2rad(np.linspace(-55,220,100))
verts=np.column_stack((17.35+.40*np.cos(theta),6.48+.40*np.sin(theta)))
loop=FancyArrowPatch(path=MPath(verts,[MPath.MOVETO]+[MPath.LINETO]*99),arrowstyle='-|>',mutation_scale=18,lw=1.7,color='black',zorder=2)
ax.add_patch(loop)
ax.text(17.95,6.5,'proliferation',ha='left',va='center',fontsize=16)
ax.text(17.95,6.0,r'$r_M B_M$',ha='left',va='center',fontsize=22,color='#173F70')
for ext in ['svg','pdf','png']:fig.savefig(P/('compartments_simple.'+ext),dpi=160)
plt.close(fig)
print('Saved simplified compartment SVG, PDF and PNG.')
