from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'data/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parent
(root / 'figures').mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(13,8))
ax.set(xlim=(0,13), ylim=(0,8)); ax.axis('off')
def box(x,y,w,h,text,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',fc=color,ec='#263d50',lw=1.5))
    ax.text(x+.16,y+h-.2,text,va='top',fontsize=11,linespacing=1.6,family='monospace')
box(4.6,2,4,4,'fact_collision\nPK collision_id\nFK date_key\nFK location_key\nFK road_key\nFK severity_key\ncollision_count (=1)\ncasualty_count; vehicle_count\nload_id; load_date (lineage)', '#d9ebfa')
box(.3,5.1,3.2,2.1,'dim_date\nPK date_key\nfull_date; year\nmonth_number; month_name', '#e7f2e5')
box(9.4,5.1,3.2,2.1,'dim_location\nPK location_key\npolice_code; police_force\narea_code; area_type', '#e7f2e5')
box(.3,.5,3.2,2.3,'dim_road\nPK road_key\nroad_code; road_type\nspeed_limit_mph\nspeed_label', '#fff0d4')
box(9.4,.5,3.2,2.3,'dim_severity\nPK severity_key\nseverity\nfatal_or_serious (0/1)', '#fff0d4')
for start,end,label in [((3.5,5.8),(4.6,5.2),'1 : many'),((9.4,5.8),(8.6,5.2),'1 : many'),((3.5,1.8),(4.6,3),'1 : many'),((9.4,1.8),(8.6,3),'1 : many')]:
    ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','color':'#263d50','lw':1.8})
    ax.text((start[0]+end[0])/2,(start[1]+end[1])/2+.1,label,fontsize=8,ha='center')
ax.set_title('Gold star schema — one fact row per valid recorded collision',fontsize=17,pad=15)
fig.savefig(root / 'figures/star_schema.png',dpi=160,bbox_inches='tight')
plt.close(fig)
