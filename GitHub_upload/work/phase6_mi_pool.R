# Independent Rubin pooling of per-imputation survey results using mitools.
suppressPackageStartupMessages(library(mitools))
args<-commandArgs(trailingOnly=TRUE); out <- if(length(args)) args[1] else 'work/phase6_results'
for(kind in c('contrasts','margins')){
 d<-read.csv(file.path(out,paste0('r_',kind,'.csv'))); d<-d[d$design=='public',]
 keys<-c('model','family','design','variance','year',if(kind=='contrasts') 'reference')
 groups<-split(seq_len(nrow(d)),interaction(d[keys],drop=TRUE,lex.order=TRUE)); rr<-list()
 for(i in seq_along(groups)){
  a<-d[groups[[i]],]; stopifnot(nrow(a)==10)
  q<-lapply(a$estimate,function(x) c(value=x)); u<-lapply(a$variance_value,function(x) matrix(x,1,1))
  m<-MIcombine(q,u); row<-a[1,keys,drop=FALSE]; row$estimate<-as.numeric(coef(m)); row$se<-sqrt(as.numeric(vcov(m))); row$df_rubin<-m$df[1]; rr[[i]]<-row
 }
 write.csv(do.call(rbind,rr),file.path(out,paste0('r_',kind,'_pooled.csv')),row.names=FALSE)
}
