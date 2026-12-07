"""Phase 6: bounded survey-logistic margins, full influence-function variance,
annual-independent sensitivity, and stratified Rao-Wu PSU bootstrap.
No existing result or manuscript is overwritten. Uses NHIS public data locally.
"""
from pathlib import Path
import argparse, math
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import expit
from scipy import stats
from analysis_phase1 import YEARS,harmonize,domains,cat_poverty
from adjusted_models import FORMULA_BASE,age_category
from revision_analysis import G1,G2,G3,THREE,holm_adjust,scalar_pool
from type_aware_refinement import classify

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'phase6_results'; OUT.mkdir(exist_ok=True)
SPECS=[('G1_broad',G1,'underscreened',YEARS),('G3_older',G3,'recent_test',YEARS),('G1_type_aware',G1,'underscreened_type',THREE),('G2_hyst',G2,'recent_test',YEARS)]

def prepare():
    res=[]
    for year in YEARS:
        d=harmonize(year); d['AGEP_A']=d.AGEP_A.where(d.AGEP_A.between(18,85))
        if year!=2023: d=classify(d)
        else: d['underscreened_type']=np.nan
        ds=domains(d)
        for g,var in [(G1,'g1'),(G2,'g2'),(G3,'g3')]: d[var]=ds[g].astype(int)
        d['gtype']=(ds[G1]&d.type_aware_known).astype(int)
        d['age21']=age_category(d,G1).astype('object'); d['age71']=age_category(d,G3).astype('object')
        yy=str(year)[-2:]; iv='IMPNUM' if year==2019 else 'IMPNUM_A'
        inc=pd.read_csv(ROOT/'raw'/str(year)/f'adultinc{yy}.csv',usecols=['HHX',iv,'POVRATTC_A'])
        assert set(inc[iv])==set(range(1,11))
        wide=inc.pivot(index='HHX',columns=iv,values='POVRATTC_A')
        assert len(wide)==len(d) and wide.shape[1]==10
        for imp in range(1,11): d[f'pov{imp}']=cat_poverty(d.HHX.map(wide[imp]))
        keep=['year','PSTRAT','PPSU','WTFA_A','g1','g2','g3','gtype','underscreened','recent_test','underscreened_type','age21','age71','race_eth','education','insurance','usual_care']+[f'pov{i}' for i in range(1,11)]
        res.append(d[keep].copy()); print('Prepared',year,flush=True)
    d=pd.concat(res,ignore_index=True); d.to_csv(OUT/'compact_public_data.csv',index=False); return d

def domain_data(base,label,g,years,imp):
    flag={'G1_broad':'g1','G3_older':'g3','G1_type_aware':'gtype','G2_hyst':'g2','G1_broad_same_type_domain':'gtype','G2_exclude_2023':'g2'}[label]
    z=base.loc[base.year.isin(years)&base[flag].eq(1)].copy()
    z['poverty']=z[f'pov{imp}']; age='age71' if g==G3 else 'age21'
    levels=['71-74','75-79','80-84','85+'] if g==G3 else ['21-29','30-39','40-49','50-65']
    z['age_cat']=pd.Categorical(z[age],categories=levels)
    for c in ['race_eth','education','insurance','usual_care','poverty']: z=z[z[c].ne('Unknown')]
    z=z[z.age_cat.notna()].reset_index(drop=True)
    return z

class Design:
    def __init__(self,base,years,nested):
        self.cols=['year','PSTRAT','PPSU'] if nested else ['PSTRAT','PPSU']
        self.strcols=self.cols[:-1]
        self.keys=base.loc[base.year.isin(years),self.cols].drop_duplicates().sort_values(self.cols).reset_index(drop=True)
        self.index=pd.MultiIndex.from_frame(self.keys)
        self.stratum=pd.factorize(pd.MultiIndex.from_frame(self.keys[self.strcols]))[0]
        self.count=np.bincount(self.stratum)
        assert self.count.min()>1
        self.df=len(self.keys)-len(self.count)
        self.blocks=[np.where(self.stratum==i)[0] for i in range(len(self.count))]
    def locate(self,z):
        ix=self.index.get_indexer(pd.MultiIndex.from_frame(z[self.cols])); assert (ix>=0).all(); return ix
    def cluster(self,values,ix):
        x=np.asarray(values,float); x=x[:,None] if x.ndim==1 else x
        a=np.zeros((len(self.keys),x.shape[1])); np.add.at(a,ix,x)
        return a
    def covariance(self,values,ix):
        a=self.cluster(values,ix); m=np.zeros((len(self.count),a.shape[1])); np.add.at(m,self.stratum,a)
        v=a-m[self.stratum]/self.count[self.stratum,None]
        s=np.sqrt(self.count[self.stratum]/(self.count[self.stratum]-1))
        v*=s[:,None]; return v.T@v
    def multiplier(self,rng):
        r=np.empty(len(self.keys))
        for idx in self.blocks:
            m=len(idx); r[idx]=rng.multinomial(m-1,np.repeat(1/m,m))*m/(m-1)
        return r

def fit(z,outcome,family):
    xdf=patsy.dmatrix(FORMULA_BASE,z,return_type='dataframe'); X=xdf.to_numpy(float)
    y=z[outcome].to_numpy(float); w=z.WTFA_A.to_numpy(float); w=w/w.mean()
    fam=sm.families.Binomial() if family=='logistic' else sm.families.Poisson()
    mod=sm.GLM(y,X,family=fam,freq_weights=w).fit(maxiter=100,tol=1e-11)
    if not mod.converged: raise RuntimeError('GLM not converged')
    b=np.asarray(mod.params); mu=expit(X@b) if family=='logistic' else np.exp(X@b)
    deriv=mu*(1-mu) if family=='logistic' else mu
    A=X.T@((w*deriv)[:,None]*X); score=(w*(y-mu))[:,None]*X; inv=np.linalg.pinv(A)
    influence=score@inv.T
    # Coefficient IF rows, counterfactual design matrices, and gradients are retained
    return b, X, y, w, influence, xdf.design_info, list(xdf.columns)

def margins(z,b,w,info,years,family,coef_if):
    Y=[]; grad=[]; direct=[]; pred=[]; matrices=[]
    for yr in years:
        a=z.copy(); a['year']=yr; X=np.asarray(patsy.build_design_matrices([info],a)[0]); eta=X@b
        mu=expit(eta) if family=='logistic' else np.exp(eta); der=mu*(1-mu) if family=='logistic' else mu
        p=np.dot(w,mu)/w.sum(); g=(w*der)@X/w.sum(); Y.append(p); grad.append(g); direct.append((w/w.sum())*(mu-p)); matrices.append(X)
        pred.append(dict(year=yr,min_pred=mu.min(),max_pred=mu.max(),n_outside=int(((mu<0)|(mu>1)).sum()),weighted_fraction_outside=w[(mu<0)|(mu>1)].sum()/w.sum()))
    G=np.stack(grad); cond=coef_if@G.T; full=cond+np.stack(direct,axis=1)
    return np.array(Y),cond,full,pred,matrices

def pairlist(years): return [(y,2019) for y in years if y!=2019]+[(2025,years[-2])]

def bootstrap(z,X,y,w,b,matrices,design,ix,B,rng):
    # Compress identical design rows, preserving each replicate's survey weights.
    xu, first, pat=np.unique(X,axis=0,return_index=True,return_inverse=True)
    pat=pat.reshape(-1); M=len(xu); xcf=[x[first] for x in matrices]
    result=[]; failed=0
    for _ in range(B):
        wr=w*design.multiplier(rng)[ix]; W=np.bincount(pat,weights=wr,minlength=M); WY=np.bincount(pat,weights=wr*y,minlength=M)
        coef=b.copy(); converged=False
        for k in range(60):
            mu=expit(xu@coef); v=mu*(1-mu); A=xu.T@((W*v)[:,None]*xu); s=xu.T@(WY-W*mu)
            step=np.linalg.pinv(A,rcond=1e-12)@s; step=np.clip(step,-5,5); coef+=step
            if np.max(np.abs(step))<1e-8: converged=True; break
        if not converged or not np.isfinite(coef).all(): failed+=1; continue
        result.append([np.dot(W,expit(x@coef))/W.sum() for x in xcf])
    return np.asarray(result),failed

def pooled_rows(records,kind):
    d=pd.DataFrame(records); group=['model','family','design','variance','year']+(['reference'] if kind=='contrast' else [])
    rows=[]
    for key,a in d.groupby(group,sort=False):
        q,u=scalar_pool(a.estimate,a.variance_value); se=math.sqrt(max(u,0)); r=dict(zip(group,key)); r.update(estimate=q,se=se,lcl=q-1.96*se,ucl=q+1.96*se,imputations=len(a))
        if kind=='contrast': r['p']=2*stats.norm.sf(abs(q/se)) if se else np.nan
        rows.append(r)
    r=pd.DataFrame(rows)
    if kind=='contrast':
        r['p_holm']=np.nan
        for _,g in r.groupby(['model','family','design','variance']): r.loc[g.index,'p_holm']=holm_adjust(g.p)
    return r

def run(base,B):
    records=[]; con=[]; coef=[]; diag=[]; bootrows=[]
    for label,g,outcome,years in SPECS:
        designs={'public':Design(base,years,False),'year_independent':Design(base,years,True)}
        for imp in range(1,11):
            z=domain_data(base,label,g,years,imp)
            for family in ['poisson','logistic']:
                b,X,y,w,IF,info,names=fit(z,outcome,family)
                val,cond,full,pred,matrices=margins(z,b,w,info,years,family,IF)
                for row in pred: diag.append(dict(model=label,family=family,imputation=imp,n=len(z),**row))
                for desname,des in designs.items():
                    ix=des.locate(z); C=des.covariance(IF,ix)
                    for j,name in enumerate(names): coef.append(dict(model=label,family=family,design=desname,imputation=imp,term=name,beta=b[j],se=np.sqrt(max(C[j,j],0))))
                    for vname,v in [('conditional',cond),('full',full)]:
                        cov=des.covariance(v,ix)
                        for i,yr in enumerate(years): records.append(dict(model=label,family=family,design=desname,variance=vname,imputation=imp,year=yr,estimate=val[i],variance_value=cov[i,i]))
                        for yr,ref in pairlist(years):
                            i=years.index(yr);j=years.index(ref); vv=cov[i,i]+cov[j,j]-2*cov[i,j]
                            con.append(dict(model=label,family=family,design=desname,variance=vname,imputation=imp,year=yr,reference=ref,estimate=val[i]-val[j],variance_value=vv))
                # Replicate refits for all income imputations, three core estimands.
                if family=='logistic' and B and label!='G2_hyst':
                    des=designs['public']; ix=des.locate(z); rng=np.random.default_rng(61071+1000*SPECS.index((label,g,outcome,years))+imp)
                    boot,failed=bootstrap(z,X,y,w,b,matrices,des,ix,B,rng)
                    if len(boot)<.95*B: print('Warning: bootstrap convergence',label,imp,len(boot),B,flush=True)
                    for yr,ref in pairlist(years):
                        i=years.index(yr);j=years.index(ref); q=boot[:,i]-boot[:,j]
                        bootrows.append(dict(model=label,family='logistic',design='public',variance='bootstrap',imputation=imp,year=yr,reference=ref,estimate=val[i]-val[j],variance_value=np.var(q,ddof=1),bootstrap_mean=q.mean(),replicates=len(q),failed=failed))
                del X,IF,cond,full,matrices
            print(label,'imputation',imp,'n',len(z),flush=True)
        # Checkpoint completed model outputs, useful even if later models fail.
        pd.DataFrame(records).to_csv(OUT/'margins_by_imputation.csv',index=False)
        pd.DataFrame(con).to_csv(OUT/'contrasts_by_imputation.csv',index=False)
        pd.DataFrame(coef).to_csv(OUT/'coefficients_by_imputation.csv',index=False)
        pd.DataFrame(diag).to_csv(OUT/'prediction_diagnostics.csv',index=False)
        pooled_rows(records,'margin').to_csv(OUT/'margins_pooled.csv',index=False)
        pooled_rows(con,'contrast').to_csv(OUT/'contrasts_pooled.csv',index=False)
        if bootrows:
            pd.DataFrame(bootrows).to_csv(OUT/'bootstrap_by_imputation.csv',index=False)
            pooled_rows(bootrows,'contrast').to_csv(OUT/'bootstrap_pooled.csv',index=False)
        print('Finished model',label,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('--bootstrap',type=int,default=0); cli.add_argument('--prepare-only',action='store_true'); cli.add_argument('--reuse',action='store_true'); args=cli.parse_args()
    base=pd.read_csv(OUT/'compact_public_data.csv',low_memory=False) if args.reuse else prepare()
    if not args.prepare_only: run(base,args.bootstrap)
