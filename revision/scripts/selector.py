#!/usr/bin/env python3
"""A calibrated execution selector. Training and test workload names never overlap."""
import argparse,json,time,math,subprocess,sys,os
from pathlib import Path
import numpy as np
from design import ROOT,CONFIGS,CASES
PHASES=['scan','selection','thread','local_merge','bcast','gather_wait','root_merge','wrapper','layout','allocation','distribution']
def features(phase,w,c):
 n,d,q,p,t=w['n'],w['d'],w['q'],c['p'],c['t'];eff=min(t,q) if c['division']=='query' else t
 if phase=='scan':return [n*d*q/(p*eff)/1e6,n*d/p/1e6,q/eff,1.0]
 if phase=='selection':return [n*q/(p*eff)/1e6,q/eff,1.0]
 if phase=='thread':return [1.0]
 if phase=='local_merge':return [q*t/100,1.0]
 if phase=='bcast':return [q*d/1e4,1.0]
 if phase=='gather_wait':return [q*p/100,n*d*q/(p*eff)/1e6,1.0]
 if phase=='root_merge':return [q*p/100,1.0]
 if phase=='wrapper':return [q/100,1.0]
 if phase=='layout':return [n*d/p/1e6,1.0]
 if phase=='allocation':return [n*d/p/1e6,n*q/p/1e6,1.0]
 if phase=='distribution':return [n*d/1e6,q*d/1e4,1.0]
 raise KeyError(phase)
def predict(model,w,c,reuse=1,cached=False):
 key=c['name']+'|'+w['metric'];coefs=model['coefficients'][key]
 phase={p:max(0,sum(a*b for a,b in zip(features(p,w,c),coefs[p]))) for p in PHASES}
 search=sum(phase[p] for p in PHASES[:8]);prepare=sum(phase[p] for p in PHASES[8:])
 if cached:prepare=0
 return dict(search_s=search,prepare_s=prepare,total_s=prepare+reuse*search,phases=phase)
def compile_policy(model):
 plans={}
 for cfg in CONFIGS:
  for metric in ['ip','l2']:
   key=cfg['name']+'|'+metric
   if key not in model['coefficients']:continue
   c=model['coefficients'][key];p,t=cfg['p'],cfg['t']
   # Algebraically collapse the additive phase model. No fit changes or test data.
   sc=[(c['scan'][0]+c['gather_wait'][1])/(p*1e6),c['scan'][1]/(p*1e6),c['selection'][0]/(p*1e6),c['scan'][2]+c['selection'][1],c['bcast'][0]/1e4,(c['local_merge'][0]*t+c['gather_wait'][0]*p+c['root_merge'][0]*p+c['wrapper'][0])/100,sum(c[z][-1] for z in PHASES[:8])]
   pr=[(c['layout'][0]+c['allocation'][0])/(p*1e6)+c['distribution'][0]/1e6,c['allocation'][1]/(p*1e6),c['distribution'][1]/1e4,sum(c[z][-1] for z in PHASES[8:])]
   plans[key]=(sc,pr)
 model['_compiled']=plans
 return model
def select(model,w,reuse=1,cached=False,max_workers=4,max_processes=4):
 if '_compiled' not in model:compile_policy(model)
 n,d,q=w['n'],w['d'],w['q'];nd=n*d;nq=n*q;qd=q*d;ndq=nd*q;best=None;minimum=float('inf')
 for c in CONFIGS:
  if c['p']*c['t']>max_workers or c['p']>max_processes:continue
  sc,pr=model['_compiled'][c['name']+'|'+w['metric']];eff=min(c['t'],q) if c['division']=='query' else c['t']
  scan=(sc[0]*ndq+sc[2]*nq+sc[3]*q)/eff+sc[1]*nd+sc[4]*qd+sc[5]*q+sc[6]
  prep=0 if cached else pr[0]*nd+pr[1]*nq+pr[2]*qd+pr[3]
  value=prep+reuse*scan
  if value<minimum:minimum=value;best=c
 if best is None:raise ValueError('No supported resource configuration')
 return best
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',default=str(ROOT/'results/analysis/selector_model.json'));p.add_argument('--case',default='test2');p.add_argument('--reuse',type=int,default=8);p.add_argument('--cached',action='store_true');p.add_argument('--max-workers',type=int,default=4);p.add_argument('--max-processes',type=int,default=4);p.add_argument('--run',action='store_true');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 model=compile_policy(json.loads(Path(a.model).read_text()));w=next(c for c in CASES if c['name']==a.case)
 t=time.perf_counter();chosen=select(model,w,a.reuse,a.cached,a.max_workers,a.max_processes);decision=time.perf_counter()-t
 print(json.dumps({'workload':w,'selected':chosen,'prediction':predict(model,w,chosen,a.reuse,a.cached),'decision_seconds':decision,'model_platform':model['environment'],'scope':'Kernel/MPI runtime after worker startup; launcher startup is recorded separately.'},indent=2))
 if a.run:
  env=os.environ.copy();env.update(UCX_VFS_ENABLE='n',OMP_WAIT_POLICY='PASSIVE',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,sm')
  if os.geteuid()==0:env.update(OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
  dest=ROOT/'results/adaptive_run.json';start=time.perf_counter()
  subprocess.run(['mpirun','--bind-to','none','-n',str(chosen['p']),sys.executable,str(ROOT/'scripts/worker.py'),'--case',w['name'],'--seed',str(a.seed),'--session','0','--only',chosen['name'],'--output',str(dest),'--reps',str(a.reuse)],env=env,check=True)
  print(json.dumps({'output':str(dest),'launcher_wall_s':time.perf_counter()-start,'note':'Launch includes imports, correctness oracle and timing windows. Each window may repeat the batch; it is not modeled as one service request.'}))
if __name__=='__main__':main()
