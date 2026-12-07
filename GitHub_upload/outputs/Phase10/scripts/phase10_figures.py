"""V6 publication figures: common testing polarity, participation and definition components.

All panels use frozen survey estimates; SVG and PDF retain editable text.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]; T=BASE/'tables'; OUT=BASE/'figures'; SRC=OUT/'source_data'; SRC.mkdir(exist_ok=True,parents=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False,'xtick.labelsize':7,'ytick.labelsize':7,'axes.titlesize':8})
MM=1/25.4; YEARS=[2019,2021,2023,2025]
BLUE='#286C9B'; TEAL='#387E73'; AMBER='#BD8246'; GREY='#737D87'; LIGHT='#C4CDD4'

def save(fig,name):
    for e in ['svg','pdf','tiff','png']:
        fig.savefig(OUT/f'{name}.{e}',dpi=600 if e=='tiff' else 240 if e=='png' else None,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)

def panel(ax,p,title): ax.set_title(f'{p}   {title}',loc='left',fontweight='bold',pad=9)
def err(ax,x,d,**kw):
    v=100*d.estimate.to_numpy(); l=100*d.lcl.to_numpy(); u=100*d.ucl.to_numpy()
    ax.errorbar(x,v,yerr=[v-l,u-v],capsize=2.3,**kw)

def fig2():
    d=pd.read_csv(T/'Table2_main_crude.csv')
    d=d[d.group.isin(['G1_underscreened_21_65_no_hyst','G3_recent_71plus_no_hyst'])].copy()
    g=d.group.eq('G1_underscreened_21_65_no_hyst')
    d.loc[g,['estimate','lcl','ucl']]=1-d.loc[g,['estimate','ucl','lcl']].to_numpy()
    d['indicator']=np.where(g,'Timely coverage, ages 21–65','Recent testing, age ≥71')
    d.to_csv(SRC/'figure2a_testing_polarity.csv',index=False)
    c=pd.read_csv(T/'v6_screening_components.csv'); c=c[c.age_band.eq('all')].copy(); c.to_csv(SRC/'figure2b_participation_components.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(183*MM,94*MM),gridspec_kw={'width_ratios':[1.05,1]})
    a,b=axs
    for lab,col,m in [('Timely coverage, ages 21–65',BLUE,'o'),('Recent testing, age ≥71',TEAL,'^')]:
        q=d[d.indicator.eq(lab)].sort_values('year'); err(a,q.year,q,fmt=m+'-',ms=4,lw=1.35,color=col,label=lab)
        for row in q.iloc[[0,-1]].itertuples(): a.annotate(f'{100*row.estimate:.1f}',(row.year,100*row.estimate),xytext=(0,7),textcoords='offset points',ha='center',fontsize=6.2,color=col)
    a.set(xticks=YEARS,xlim=(2018.5,2025.5),ylim=(20,90),ylabel='Weighted prevalence, %',xlabel='Survey year');a.grid(axis='y',alpha=.22);panel(a,'a','Testing indicators')
    a.legend(loc='lower left',fontsize=6.5)
    colors=[BLUE,AMBER]; labs=['Never tested','Previously tested but overdue']; bottom=np.zeros(4)
    for k,col,lab in zip(['never_tested','previously_tested_overdue'],colors,labs):
        q=c[c.component.eq(k)].set_index('year').loc[YEARS]; v=q.estimate.to_numpy()*100
        b.bar(YEARS,v,bottom=bottom,width=1.15,color=col,label=lab,edgecolor='white',linewidth=.5,zorder=2)
        for x,bb,vv in zip(YEARS,bottom,v):b.text(x,bb+vv/2,f'{vv:.1f}',ha='center',va='center',fontsize=6.6,color='white' if col==BLUE else '#232A30',fontweight='medium')
        bottom+=v
    t=c[c.component.eq('total_underscreened')].set_index('year').loc[YEARS]
    assert np.allclose(bottom,100*t.estimate)
    err(b,YEARS,t,fmt='none',ecolor='#30363A',lw=.9,zorder=3)
    b.set(xticks=YEARS,xlim=(2018.2,2025.8),ylim=(0,30),ylabel='Share of eligible age group, %',xlabel='Survey year');b.grid(axis='y',alpha=.2,zorder=0);panel(b,'b','Components of underscreening')
    b.legend(loc='upper left',bbox_to_anchor=(0,-.19),ncol=1,fontsize=6.5)
    fig.tight_layout(rect=[0,.08,1,1],w_pad=2.0);save(fig,'Figure2_testing_and_components')

def fig3():
    d=pd.read_csv(T/'preferred_logistic_full_margins.csv');d=d[d.model.isin(['G1_broad_same_type_domain','G1_type_aware'])];d.to_csv(SRC/'figure3a_definition_comparison.csv',index=False)
    c=pd.read_csv(T/'v6_definition_gap_components.csv');c.to_csv(SRC/'figure3b_gap_components.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(183*MM,105*MM),gridspec_kw={'width_ratios':[1,1.05]});a,b=axs
    for mod,lab,col,m,off in [('G1_broad_same_type_domain','Broad window',GREY,'o',-.10),('G1_type_aware','Type-aware',BLUE,'s',.10)]:
        q=d[d.model.eq(mod)].sort_values('year');err(a,q.year+off,q,fmt=m,ms=4,lw=1.15,color=col,label=lab)
    a.axvspan(2022.65,2023.35,color='#E3E7EA',alpha=.8,zorder=0);a.text(2023,31.7,'Type not\ncollected',ha='center',va='top',fontsize=6.3,color='#505A61')
    a.set(xticks=YEARS,xlim=(2018.45,2025.55),ylim=(17,33),ylabel='Adjusted underscreening, %',xlabel='Survey year');a.grid(axis='y',alpha=.22);panel(a,'a','Same-sample definitions');a.legend(loc='upper left',fontsize=6.5)
    cats=['age30_65_3to5_pap_yes_hpv_no','age30_65_recent3_both_no','age21_29_recent_pap_no','age30_65_3to5_other_hpv_no']
    labs=['30–65, 3–<5 y: Pap yes, HPV no','30–65, <3 y: Pap and HPV no','21–29, <3 y: Pap no','30–65, 3–<5 y: HPV no, Pap not yes']
    cols=[BLUE,AMBER,TEAL,LIGHT];yrs=[2019,2021,2025];bb=np.zeros(3)
    for k,lab,col in zip(cats,labs,cols):
        q=c[c.component.eq(k)].set_index('year').loc[yrs];v=100*q.estimate.to_numpy();b.bar(yrs,v,bottom=bb,color=col,width=1.17,label=lab,edgecolor='white',linewidth=.5,zorder=2)
        for x,z,w in zip(yrs,bb,v):
            if w>=1.0:b.text(x,z+w/2,f'{w:.2f}',ha='center',va='center',fontsize=6.3,color='white' if col in [BLUE,TEAL] else '#242B30')
        bb+=v
    total=c[c.component.eq('total_definition_gap')].set_index('year').loc[yrs]
    assert np.allclose(bb,100*total.estimate)
    err(b,yrs,total,fmt='none',ecolor='#30363A',lw=.9,zorder=3)
    for x,p,u in zip(yrs,bb,100*total.ucl):b.text(x,u+.12,f'{p:.2f}',ha='center',fontsize=6.6,fontweight='bold')
    b.set(xticks=yrs,xlim=(2018.0,2026),ylim=(0,6.55),ylabel='Contribution to definition gap, pp',xlabel='Survey year');b.grid(axis='y',alpha=.2,zorder=0);panel(b,'b','Sources of reclassification');b.legend(loc='upper left',bbox_to_anchor=(0,-.17),fontsize=6.15,ncol=1,handlelength=1.4)
    fig.tight_layout(rect=[0,.11,1,1],w_pad=2.1);save(fig,'Figure3_definitions_and_reclassification')

if __name__=='__main__':fig2();fig3();print('V6 Figures 2 and 3 exported in SVG, PDF, TIFF and PNG')
