"""Supplementary model updates: same type-aware domain, and hysterectomy without 2023."""
import pandas as pd
import phase6_inference as m
from revision_analysis import G1,G2,THREE
base=pd.read_csv(m.OUT/'compact_public_data.csv',low_memory=False)
m.OUT=m.OUT/'extra';m.OUT.mkdir(exist_ok=True)
m.SPECS=[('G1_broad_same_type_domain',G1,'underscreened',THREE),('G2_exclude_2023',G2,'recent_test',THREE)]
m.run(base,0)
