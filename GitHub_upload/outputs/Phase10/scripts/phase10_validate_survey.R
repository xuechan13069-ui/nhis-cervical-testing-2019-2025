# Independent R survey verification of the V6 descriptive component means and SEs.
args <- commandArgs(trailingOnly=TRUE)
base <- normalizePath(args[1], mustWork=TRUE)
if(length(args)>1) .libPaths(c(normalizePath(args[2], mustWork=TRUE), .libPaths()))
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu='fail', survey.adjust.domain.lonely=FALSE)
dat <- read.csv(file.path(base,'evidence','Phase10','composition_validation_input.csv'))
comp <- read.csv(file.path(base,'tables','v6_screening_components.csv'))
gap <- read.csv(file.path(base,'tables','v6_definition_gap_components.csv'))
con <- read.csv(file.path(base,'tables','v6_screening_component_contrasts.csv'))
results <- list(); pos <- 0L
for(y in sort(unique(dat$year))) {
  d <- dat[dat$year==y,]
  s <- svydesign(id=~PPSU,strata=~PSTRAT,weights=~WTFA_A,nest=TRUE,data=d)
  for(band in c('all','21-29','30-65')) {
    sub <- if(band=='all') subset(s,primary_domain==1) else subset(s,primary_domain==1 & age_band==band)
    z <- svymean(~never_tested+previously_tested_overdue+total_underscreened,sub)
    for(k in names(coef(z))) {
      q <- comp[comp$year==y & comp$age_band==band & comp$component==k,]
      pos <- pos+1L
      results[[pos]] <- data.frame(block='screening',year=y,age_band=band,component=k,r_est=unname(coef(z)[k]),r_se=unname(SE(z)[k]),python_est=q$estimate,python_se=q$se)
    }
  }
  if(y!=2023) {
    sub <- subset(s,type_domain==1)
    z <- svymean(~age21_29_recent_pap_no+age30_65_3to5_pap_yes_hpv_no+age30_65_3to5_other_hpv_no+age30_65_recent3_both_no+total_definition_gap,sub)
    for(k in names(coef(z))) {
      q <- gap[gap$year==y & gap$component==k,]
      pos <- pos+1L
      results[[pos]] <- data.frame(block='definition',year=y,age_band='all',component=k,r_est=unname(coef(z)[k]),r_se=unname(SE(z)[k]),python_est=q$estimate,python_se=q$se)
    }
  }
}
ans <- do.call(rbind,results)
ans$abs_est_diff <- abs(ans$r_est-ans$python_est)
ans$abs_se_diff <- abs(ans$r_se-ans$python_se)
stopifnot(nrow(ans)==51, max(ans$abs_est_diff)<1e-10,max(ans$abs_se_diff)<1e-10)
write.csv(ans,file.path(base,'tables','v6_independent_R_survey_validation.csv'),row.names=FALSE)
cr <- list()
for(i in seq_len(nrow(con))) {
  q <- con[i,]; a <- ans[ans$block=='screening' & ans$year==q$reference & ans$age_band==q$age_band & ans$component==q$component,]; b<- ans[ans$block=='screening' & ans$year==q$year & ans$age_band==q$age_band & ans$component==q$component,]
  cr[[i]] <- cbind(q,r_est=b$r_est-a$r_est,r_se=sqrt(a$r_se^2+b$r_se^2))
}
cr <- do.call(rbind,cr); cr$abs_est_diff <- abs(cr$r_est-cr$estimate); cr$abs_se_diff <- abs(cr$r_se-cr$se)
stopifnot(nrow(cr)==18,max(cr$abs_est_diff)<1e-10,max(cr$abs_se_diff)<1e-10)
write.csv(cr,file.path(base,'tables','v6_independent_R_contrast_validation.csv'),row.names=FALSE)
cat('R survey ',as.character(packageVersion('survey')),': ',nrow(ans),' annual estimates, ',nrow(cr),' contrasts; maximum absolute differences (estimate, SE): ', max(c(ans$abs_est_diff,cr$abs_est_diff)), ', ', max(c(ans$abs_se_diff,cr$abs_se_diff)), '\n', sep='')
