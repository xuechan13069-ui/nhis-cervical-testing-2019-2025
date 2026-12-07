# Independent R survey 4.5 check of the NHIS public-use design.
# Uses only the harmonized compact public data; fits all models independently.
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu='fail',survey.adjust.domain.lonely=FALSE)
args <- commandArgs(trailingOnly=TRUE)
out <- if(length(args)) args[1] else 'work/phase6_results'
d <- read.csv(file.path(out,'compact_public_data.csv'), check.names=FALSE, stringsAsFactors=FALSE)
years <- c(2019,2021,2023,2025)
specs <- list(
 list(label='G1_broad',flag='g1',y='underscreened',age='age21',years=years),
 list(label='G3_older',flag='g3',y='recent_test',age='age71',years=years),
 list(label='G1_type_aware',flag='gtype',y='underscreened_type',age='age21',years=c(2019,2021,2025)),
 list(label='G2_hyst',flag='g2',y='recent_test',age='age21',years=years))
if(length(args)>=2 && args[2]=='extras'){
 specs<-list(list(label='G1_broad_same_type_domain',flag='gtype',y='underscreened',age='age21',years=c(2019,2021,2025)),list(label='G2_exclude_2023',flag='g2',y='recent_test',age='age21',years=c(2019,2021,2025)))
 out<-file.path(out,'extra');dir.create(out,showWarnings=FALSE)
}
form <- outcome~yearf+agef+racef+educf+insf+caref+povf
makef <- function(v,ref) relevel(factor(v),ref=ref)
design <- function(z,nested=FALSE){
 if(nested){z$stratum_r<-interaction(z$year,z$PSTRAT,drop=TRUE); z$psu_r<-interaction(z$year,z$PSTRAT,z$PPSU,drop=TRUE)} else {z$stratum_r<-factor(z$PSTRAT); z$psu_r<-interaction(z$PSTRAT,z$PPSU,drop=TRUE)}
 svydesign(id=~psu_r,strata=~stratum_r,weight=~WTFA_A,data=z,nest=TRUE)
}

term_py <- function(term){
 if(term=='(Intercept)') return('Intercept')
 for (k in c('yearf','agef','racef','educf','insf','caref','povf')){
  if(startsWith(term,k)){
   prefix <- switch(k,yearf='C(year, Treatment(2019))',agef='C(age_cat)',racef="C(race_eth, Treatment('NH White'))",educf="C(education, Treatment('Bachelor+'))",insf="C(insurance, Treatment('Insured'))",caref="C(usual_care, Treatment('Yes'))",povf="C(poverty, Treatment('>400% FPL'))")
   return(paste0(prefix,'[T.',substring(term,nchar(k)+1),']'))
  }
 }
 stop(paste('Unrecognized coefficient:',term))
}

means <- list(); j<-1
for(s in specs){
 for(year in s$years){
  z<-d[d$year==year,]; z$analysis_domain<-z[[s$flag]]==1; z$outcome<-z[[s$y]]
  des<-design(z); dom<-subset(des,analysis_domain)
  est<-svymean(~outcome,dom,na.rm=TRUE)
  means[[j]]<-data.frame(model=s$label,year=year,n=sum(z$analysis_domain),estimate=as.numeric(coef(est)),se=as.numeric(SE(est)),df=degf(des));j<-j+1
 }
}
write.csv(do.call(rbind,means),file.path(out,'r_crude.csv'),row.names=FALSE)

coeff<-list(); margins<-list(); contrasts<-list(); k<-1; j<-1; h<-1
for(s in specs){
 z0<-d[d$year %in% s$years,]; agelevels<-if(s$age=='age71') c('71-74','75-79','80-84','85+') else c('21-29','30-39','40-49','50-65')
 for(imp in 1:10){
  z<-z0; z$yearf<-factor(z$year,levels=s$years); z$agef<-factor(z[[s$age]],levels=agelevels)
  z$racef<-makef(z$race_eth,'NH White'); z$educf<-makef(z$education,'Bachelor+'); z$insf<-makef(z$insurance,'Insured'); z$caref<-makef(z$usual_care,'Yes'); z$povf<-makef(z[[paste0('pov',imp)]],'>400% FPL')
  z$outcome<-z[[s$y]]
  z$analysis_domain<-z[[s$flag]]==1 & !is.na(z$agef) & z$race_eth!='Unknown' & z$education!='Unknown' & z$insurance!='Unknown' & z$usual_care!='Unknown' & z[[paste0('pov',imp)]]!='Unknown'
  # Drop unused levels on the domain, while retaining all public design units.
  for(desname in if(imp==1) c('public','year_independent') else c('public')){
   des<-design(z,nested=desname=='year_independent'); dom<-subset(des,analysis_domain)
   for(family in c('poisson','logistic')){
    fam<-if(family=='logistic') quasibinomial(link='logit') else quasipoisson(link='log')
    fit<-svyglm(form,design=dom,family=fam,control=glm.control(epsilon=1e-11,maxit=100))
    b<-coef(fit); v<-vcov(fit); if(anyNA(b)) stop('Rank-deficient R model')
    coeff[[k]]<-data.frame(model=s$label,family=family,design=desname,imputation=imp,term=vapply(names(b),term_py,character(1)),beta=as.numeric(b),se=sqrt(diag(v)),n=nrow(dom$variables));k<-k+1
    a<-dom$variables; w<-weights(dom,type='sampling'); X<-model.matrix(fit); y<-a$outcome; mu<-as.numeric(fitted(fit)); dw<-if(family=='logistic') mu*(1-mu) else mu
    A<-crossprod(X,X*(w*dw)); inv<-solve(A); Z<-matrix(0,nrow(a),length(s$years)); gr<-matrix(0,length(s$years),length(b)); p<-rep(NA_real_,length(s$years))
    for(i in seq_along(s$years)){
      cf<-a; cf$yearf<-factor(s$years[i],levels=s$years); mX<-model.matrix(delete.response(terms(fit)),cf,contrasts.arg=fit$contrasts,xlev=fit$xlevels)
      mX<-mX[,names(b),drop=FALSE]; eta<-as.numeric(mX%*%b); pred<-if(family=='logistic') plogis(eta) else exp(eta); derivative<-if(family=='logistic') pred*(1-pred) else pred
      p[i]<-sum(w*pred)/sum(w); gr[i,]<-colSums(mX*(w*derivative))/sum(w)
      # Per-unit linearized value *without* survey weight, supplied to svytotal.
      Z[,i]<-(pred-p[i])/sum(w)+as.numeric((X*(y-mu))%*%inv%*%gr[i,])
    }
    colnames(Z)<-paste0('lin',s$years); tmp<-dom; tmp$variables<-cbind(tmp$variables,as.data.frame(Z))
    fullcov<-vcov(svytotal(as.formula(paste('~',paste(colnames(Z),collapse='+'))),tmp)); condcov<-gr%*%v%*%t(gr)
    for(vname in c('conditional','full')){
     C<-if(vname=='conditional') condcov else fullcov
     for(i in seq_along(s$years)) {margins[[j]]<-data.frame(model=s$label,family=family,design=desname,variance=vname,imputation=imp,year=s$years[i],estimate=p[i],variance_value=C[i,i]); j<-j+1}
     pairs<-rbind(cbind(s$years[-1],2019),c(2025,s$years[length(s$years)-1]))
     for(t in seq_len(nrow(pairs))){i<-match(pairs[t,1],s$years);l<-match(pairs[t,2],s$years);contrasts[[h]]<-data.frame(model=s$label,family=family,design=desname,variance=vname,imputation=imp,year=pairs[t,1],reference=pairs[t,2],estimate=p[i]-p[l],variance_value=C[i,i]+C[l,l]-2*C[i,l]);h<-h+1}
    }
   }
  }
  cat('R',s$label,'imputation',imp,'\n'); flush.console()
 }
 write.csv(do.call(rbind,coeff),file.path(out,'r_coefficients.csv'),row.names=FALSE)
 write.csv(do.call(rbind,margins),file.path(out,'r_margins.csv'),row.names=FALSE)
 write.csv(do.call(rbind,contrasts),file.path(out,'r_contrasts.csv'),row.names=FALSE)
}
cat('R version:',R.version.string,'; survey',as.character(packageVersion('survey')),'\n')
