# Independent R survey verification of V6.1 alternative classification.
args <- commandArgs(trailingOnly=TRUE)
base <- normalizePath(args[1],mustWork=TRUE)
if(length(args)>1) .libPaths(c(normalizePath(args[2],mustWork=TRUE),.libPaths()))
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu='fail',survey.adjust.domain.lonely=FALSE)
d <- read.csv(file.path(base,'evidence','Phase11','dual_no_validation_input.csv'))
p <- read.csv(file.path(base,'tables','v6_1_dual_no_design_estimates.csv'))
c <- read.csv(file.path(base,'tables','v6_1_dual_no_endpoint_contrasts.csv'))
res <- list();j<-0L
for(y in sort(unique(d$year))) {
  sub <- d[d$year==y,]
  des <- svydesign(id=~PPSU,strata=~PSTRAT,weights=~WTFA_A,nest=TRUE,data=sub)
  z1 <- svymean(~flag_dual_no+alt_indeterminate+alt_bound_lower+alt_bound_upper,subset(des,primary_domain==1))
  z2 <- svymean(~alt_type+alt_broad+alt_gap,subset(des,alt_classifiable==1))
  for(z in list(z1,z2)) for(k in names(coef(z))) {
    q<-p[p$year==y&p$indicator==k,]
    j<-j+1L;res[[j]]<-data.frame(year=y,indicator=k,r_est=unname(coef(z)[k]),r_se=unname(SE(z)[k]),python_est=q$estimate,python_se=q$se)
  }
}
r<-do.call(rbind,res);r$abs_est_diff<-abs(r$r_est-r$python_est);r$abs_se_diff<-abs(r$r_se-r$python_se)
stopifnot(nrow(r)==21,max(r$abs_est_diff)<1e-10,max(r$abs_se_diff)<1e-10)
write.csv(r,file.path(base,'tables','v6_1_independent_R_validation.csv'),row.names=FALSE)
lr<-list()
for(i in seq_len(nrow(c))) {
  q<-c[i,];a<-r[r$year==q$reference&r$indicator==q$indicator,];b<-r[r$year==q$year&r$indicator==q$indicator,]
  lr[[i]]<-cbind(q,r_est=b$r_est-a$r_est,r_se=sqrt(a$r_se^2+b$r_se^2))
}
x<-do.call(rbind,lr);x$abs_est_diff<-abs(x$r_est-x$estimate);x$abs_se_diff<-abs(x$r_se-x$se)
stopifnot(nrow(x)==2,max(x$abs_est_diff)<1e-10,max(x$abs_se_diff)<1e-10)
write.csv(x,file.path(base,'tables','v6_1_independent_R_contrast_validation.csv'),row.names=FALSE)
cat('PASS R survey ',as.character(packageVersion('survey')),': ',nrow(r),' annual estimates and ',nrow(x),' contrasts; max estimate/SE discrepancies ',max(c(r$abs_est_diff,x$abs_est_diff)),' / ',max(c(r$abs_se_diff,x$abs_se_diff)),'\n',sep='')
