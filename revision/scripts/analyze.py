#!/usr/bin/env python3
import argparse,json,csv,hashlib,time,statistics,math
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from design import ROOT,CONFIGS,CASES
from selector import PHASES,features,predict,select
p=argparse.ArgumentParser();p.add_argument('--input',default='linux_controlled');p.add_argument('--output',default='analysis');a=p.parse_args()
folder=ROOT/'results'/a.input;out=ROOT/'results'/a.output;out.mkdir(exist_ok=True,parents=True)
rows=[]
for f in sorted(folder.glob('s*_seed*_p*.json')):
 if f.name.endswith('.launch.json'):continue
 rows.extend(json.loads(f.read_text()))
if not rows:raise SystemExit('No measurements')
aggregates={};paired={}
for r in rows:
 name=r['config']['name'];c=r['case'];key=(c['name'],name);paired[(c['name'],name,r['session'],r['seed'])]=r
 if 'faiss' in name:
  v={'search':float(np.median(r['search_samples'])),'prepare':r['prepare_s']}
 else:
  if not r['exact_top10']:raise RuntimeError('Incorrect search')
  v={p:float(np.median([w[p] for w in r['windows']])) for p in PHASES[:8]+['search']}
  v.update(layout=r['layout_s'],allocation=max(0,r['construct_s']-r['layout_s']),distribution=r['distribution_s'],prepare=r['prepare_s'])
 r['_median']=v;aggregates.setdefault(key,[]).append(r)
summary=[]
for (case,name),rr in aggregates.items():
 vals=[r['_median']['search'] for r in rr];prep=[r['_median']['prepare'] for r in rr]
 z={'case':case,'split':rr[0]['case']['split'],'method':name,'n':rr[0]['case']['n'],'d':rr[0]['case']['d'],'q':rr[0]['case']['q'],'metric':rr[0]['case']['metric'],'median_s':float(np.median(vals)),'q1_s':float(np.quantile(vals,.25)),'q3_s':float(np.quantile(vals,.75)),'prepare_s':float(np.median(prep)),'sample_count':len(rr)}
 summary.append(z)
def save_csv(name,rr):
 if not rr:return
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
save_csv('measurements.csv',summary)
train=[c for c in CASES if c['split']=='train'];test=[c for c in CASES if c['split'] in ['test','public']]
model={'version':1,'training_cases':[c['name'] for c in train],'test_cases':[c['name'] for c in test],'coefficients':{},'environment':json.loads((folder/'environment.json').read_text()),'method':'Nonnegative least squares on median session-seed phase times; whole-workload holdout; per configuration and metric.','units':'seconds','scope':'processes already launched; dataset distribution and allocation included in prepare; no measured network model'}
for cfg in CONFIGS:
 for metric in ['ip','l2']:
  cc=[c for c in train if c['metric']==metric and (c['name'],cfg['name']) in aggregates]
  if not cc:continue
  coef={}
  for phase in PHASES:
   X=np.array([features(phase,c,cfg) for c in cc]);y=np.array([np.median([r['_median'][phase] for r in aggregates[c['name'],cfg['name']]]) for c in cc])
   scale=np.linalg.norm(X,axis=0);scale[scale==0]=1
   beta,_=nnls(X/scale,y,maxiter=1000);coef[phase]=(beta/scale).tolist()
  model['coefficients'][cfg['name']+'|'+metric]=coef
(out/'selector_model.json').write_text(json.dumps(model,indent=2))
def observed(c,cfg,R,cached=False):
 rr=aggregates[c['name'],cfg['name']];return float(np.median([(0 if cached else r['_median']['prepare'])+R*r['_median']['search'] for r in rr]))
# Best static uses calibration only, minimizing geometric mean ratio to each training oracle.
policies={};evaluation=[];predictions=[]
for R,cached,label in [(1,False,'R1'),(8,False,'R8'),(64,False,'R64'),(1,True,'cached')]:
 eligible=[c for c in train if all((c['name'],cfg['name']) in aggregates for cfg in CONFIGS)]
 ratios={cfg['name']:[] for cfg in CONFIGS}
 for c in eligible:
  best=min(observed(c,cfg,R,cached) for cfg in CONFIGS)
  for cfg in CONFIGS:ratios[cfg['name']].append(observed(c,cfg,R,cached)/best)
 static=min(CONFIGS,key=lambda x:np.mean(np.log(ratios[x['name']])));policies[label]=static['name']
 for c in test:
  if not all((c['name'],cfg['name']) in aggregates for cfg in CONFIGS):continue
  chosen=select(model,c,R,cached)
  times={cfg['name']:observed(c,cfg,R,cached) for cfg in CONFIGS};oracle=min(times,key=times.get);sel=times[chosen['name']];base=times[static['name']]
  dec=[]
  for _ in range(101):
   start=time.perf_counter_ns();select(model,c,R,cached);dec.append((time.perf_counter_ns()-start)*1e-9)
  overhead=float(np.median(dec))
  evaluation.append(dict(case=c['name'],split=c['split'],policy=label,chosen=chosen['name'],oracle=oracle,best_static=static['name'],selected_s=sel,oracle_s=times[oracle],static_s=base,regret=sel/times[oracle]-1,regret_with_decision=(sel+overhead)/times[oracle]-1,static_speedup=base/sel,static_speedup_with_decision=base/(sel+overhead),top1=chosen['name']==oracle,within5=sel<=times[oracle]*1.05,decision_s=overhead))
  for cfg in CONFIGS:
   predicted=predict(model,c,cfg,R,cached)['total_s'];actual=times[cfg['name']]
   predictions.append(dict(case=c['name'],policy=label,method=cfg['name'],actual_s=actual,predicted_s=predicted,relative_error=abs(predicted-actual)/actual))
save_csv('selector_evaluation.csv',evaluation);save_csv('prediction_errors.csv',predictions)
ablation=[]
for c in CASES:
 names=[f'{l}_{s}_q_p1t1' for l,s in [('row','scalar'),('row','v4'),('tile','scalar'),('tile','v4')]]
 if not all((c['name'],nm) in aggregates for nm in names):continue
 ts=[float(np.median([r['_median']['search'] for r in aggregates[c['name'],nm]])) for nm in names]
 ablation.append(dict(case=c['name'],split=c['split'],row_scalar_s=ts[0],row_simd_s=ts[1],tile_scalar_s=ts[2],tile_simd_s=ts[3],row_simd_gain=ts[0]/ts[1],layout_scalar_gain=ts[0]/ts[2],tile_simd_gain=ts[2]/ts[3],combined_gain=ts[0]/ts[3]))
save_csv('ablation.csv',ablation)
scaling=[]
for c in CASES:
 for P in [1,2,4]:
  name=f'tile_v4_q_p{P}t1';ref='tile_v4_q_p1t1'
  if (c['name'],name) not in aggregates:continue
  ratios=[]
  for r in aggregates[c['name'],name]:
   baseline=paired[(c['name'],ref,r['session'],r['seed'])];ratios.append(baseline['_median']['search']/r['_median']['search'])
  rr=aggregates[c['name'],name]
  scaling.append(dict(case=c['name'],p=P,speedup=float(np.median(ratios)),efficiency=float(np.median(ratios))/P,**{phase+'_ms':float(np.median([r['_median'][phase] for r in rr]))*1000 for phase in ['search','bcast','scan','selection','gather_wait','root_merge','prepare']}))
save_csv('scaling_phases.csv',scaling)
res={'status':'PASS','measured_rows':len(rows),'kernel_rows':sum('faiss' not in r['config']['name'] for r in rows),'faiss_rows':sum('faiss' in r['config']['name'] for r in rows),'workloads':len({r['case']['name'] for r in rows}),'sessions':sorted({r['session'] for r in rows}),'seeds':sorted({r['seed'] for r in rows}),'train_cases':len(train),'held_out_cases':len(test),'static_policies':policies,'selector':{},'power_and_nodes':'New measurements are from one Linux host. Controlled Mac reruns and physical multi-node measurements remain pending.'}
for label in policies:
 ev=[e for e in evaluation if e['policy']==label];pe=[e for e in predictions if e['policy']==label]
 res['selector'][label]={'top1_accuracy':np.mean([e['top1'] for e in ev]),'within5_accuracy':np.mean([e['within5'] for e in ev]),'median_regret':np.median([e['regret'] for e in ev]),'max_regret':max(e['regret'] for e in ev),'median_static_speedup':np.median([e['static_speedup'] for e in ev]),'median_static_speedup_with_decision':np.median([e['static_speedup_with_decision'] for e in ev]),'median_decision_us':np.median([e['decision_s'] for e in ev])*1e6,'median_prediction_relative_error':np.median([e['relative_error'] for e in pe])}
res['faiss_min_overlap']=min(r['top10_overlap'] for r in rows if 'faiss' in r['config']['name'])
(out/'summary.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
