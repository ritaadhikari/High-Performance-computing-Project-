#!/usr/bin/env python3
import json,hashlib,math
from pathlib import Path
from design import ROOT,CASES,CONFIGS
from selector import select,predict,compile_policy
folder=ROOT/'results/linux_controlled';rows=[]
for f in folder.glob('s*_seed*_p*.json'):
 if not f.name.endswith('.launch.json'):rows+=json.loads(f.read_text())
expected={(c['name'],v['name'],s,seed) for c in CASES for v in CONFIGS for s in [1,2,3] for seed in [42,123]}
actual=set();sample_checks=0;max_phase_error=0
for r in rows:
 if r['config']['name'].startswith('faiss'):continue
 key=(r['case']['name'],r['config']['name'],r['session'],r['seed']);assert key not in actual;actual.add(key)
 assert r['exact_top10'] and r['actual_threads']==r['config']['t']
 assert len({p['host'] for p in r['rank_placement']})==1
 assert len(r['windows'])==3
 for w in r['windows']:
  e=abs(sum(w[p] for p in ['scan','selection','thread','local_merge','bcast','gather_wait','root_merge','wrapper'])-w['search']);max_phase_error=max(max_phase_error,e);assert e<1e-8 and w['search']>0;sample_checks+=1
assert actual==expected,(len(actual),len(expected),expected-actual)
faiss=[r for r in rows if r['config']['name'].startswith('faiss')];assert len(faiss)==312 and all(r['top10_overlap']==1 for r in faiss)
model=json.loads((ROOT/'results/analysis/selector_model.json').read_text());assert not set(model['training_cases'])&set(model['test_cases']);decisions=0
for c in CASES:
 for R in [1,8,64]:
  for cached in [False,True]:
   direct=min(CONFIGS,key=lambda cfg:predict(model,c,cfg,R,cached)['total_s']);assert direct['name']==select(model,c,R,cached)['name'];decisions+=1
source=hashlib.sha256((ROOT/'src/kernel.cpp').read_bytes()).hexdigest();assert source==json.loads((folder/'environment.json').read_text())['source_sha256']
result={'status':'PASS','expected_kernel_rows':len(expected),'actual_kernel_rows':len(actual),'faiss_rows':len(faiss),'window_phase_accounting_checks':sample_checks,'max_additive_phase_error_seconds':max_phase_error,'collapsed_selector_checks':decisions,'source_sha256':source,'train_test_disjoint':True}
(ROOT/'results/revision_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
