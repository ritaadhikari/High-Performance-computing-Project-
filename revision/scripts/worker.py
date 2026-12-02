#!/usr/bin/env python3
"""One workload/seed block under MPI. Root-path phases add to measured search time."""
import os,time,json,argparse,platform,socket
import numpy as np
from mpi4py import MPI
from kernel import Kernel
from design import CONFIGS,CASES,ROOT,inputs
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--session',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--reps',type=int,default=3);p.add_argument('--min-ms',type=float,default=10);p.add_argument('--only');p.add_argument('--n',type=int);a=p.parse_args()
comm=MPI.COMM_WORLD;rank=comm.rank;P=comm.size
c=dict(next(x for x in CASES if x['name']==a.case))
if a.n:c.update(n=a.n,name='weak_p'+str(P),split='weak')
# Pin disjoint worker slots within the permitted CPU allocation on Linux.
original_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
if original_affinity:
 slots=original_affinity[rank*4//P:(rank+1)*4//P]
 if slots:os.sched_setaffinity(0,slots)
hosts=comm.gather({'rank':rank,'host':socket.gethostname(),'affinity':sorted(os.sched_getaffinity(0)) if original_affinity else None},root=0)
configs=[v for v in CONFIGS if v['p']==P and (not a.only or v['name']==a.only)]
rng=np.random.default_rng(91000+a.session*1009+a.seed);rng.shuffle(configs)
if rank==0:
 x,y=inputs(c,a.seed)
 oracle=Kernel(x,y,dict(t=1,layout='row',simd=0,division='query'),c['b'],c['metric']);oracle.run();ref_s,ref_i=oracle.answer();oracle.close()
else:x=None;y=np.empty((c['q'],c['d']),'float32')
counts=[c['n']*(r+1)//P-c['n']*r//P for r in range(P)];offsets=[c['n']*r//P for r in range(P)]
local=np.empty((counts[rank],c['d']),'float32');comm.Barrier();t=time.perf_counter()
comm.Scatterv([x,[n*c['d'] for n in counts],[n*c['d'] for n in offsets],MPI.FLOAT] if rank==0 else None,local,root=0)
comm.Bcast(y,root=0);distribution=comm.allreduce(time.perf_counter()-t,op=MPI.MAX)
rows=[]
for cfg in configs:
 comm.Barrier();t=time.perf_counter();k=Kernel(local,y,cfg,c['b'],c['metric']);construct=comm.allreduce(time.perf_counter()-t,op=MPI.MAX);layout=comm.allreduce(k.layout(),op=MPI.MAX)
 send_s=np.empty((c['q'],10),'float32');send_i=np.empty((c['q'],10),'uint64');recv_s=np.empty((P,c['q'],10),'float32') if rank==0 else None;recv_i=np.empty((P,c['q'],10),'uint64') if rank==0 else None
 last=None
 def search():
  global last
  comm.Barrier();start=time.perf_counter();t=start;comm.Bcast(y,root=0);bcast=time.perf_counter()-t
  k.query(y);k.run();kp=k.phase();s,ids=k.answer(offsets[rank])
  t=time.perf_counter();comm.Gather(s,recv_s,root=0);comm.Gather(ids,recv_i,root=0);gather=time.perf_counter()-t
  t=time.perf_counter()
  if rank==0:
   ss=np.empty_like(ref_s);ii=np.empty_like(ref_i)
   for qi in range(c['q']):
    v=recv_s[:,qi,:].reshape(-1);ix=recv_i[:,qi,:].reshape(-1);order=np.lexsort((ix,-v))[:10];ss[qi]=v[order];ii[qi]=ix[order]
   last=(ss,ii)
  merge=time.perf_counter()-t;total=time.perf_counter()-start
  other=max(0.0,total-bcast-gather-merge-float(kp.sum()))
  phases={'scan':float(kp[0]),'selection':float(kp[1]),'thread':float(kp[2]),'local_merge':float(kp[3]),'bcast':bcast,'gather_wait':gather,'root_merge':merge,'wrapper':other,'search':total}
  comm.Barrier()
  return phases
 search()
 if rank==0:
  assert np.array_equal(ref_i,last[1]) and np.array_equal(ref_s.view('uint32'),last[0].view('uint32')),(c,cfg,'exact top10 mismatch')
 windows=[]
 for rep in range(a.reps):
  vals=[];start=time.perf_counter()
  while True:
   vals.append(search());more=comm.bcast(time.perf_counter()-start<a.min_ms/1000 if rank==0 else None,root=0)
   if not more:break
  if rank==0:windows.append({key:float(np.mean([v[key] for v in vals])) for key in vals[0]}|{'iterations':len(vals)})
 if rank==0:
  if not (np.array_equal(ref_i,last[1]) and np.array_equal(ref_s.view('uint32'),last[0].view('uint32'))):raise RuntimeError('Post-timing exactness failed')
  rows.append(dict(case=c,config=cfg,session=a.session,seed=a.seed,windows=windows,layout_s=layout,construct_s=construct,distribution_s=distribution,prepare_s=construct+distribution,exact_top10=True,actual_threads=k.actual_threads(),rank_placement=hosts))
 k.close()
# Competitive exact search, same input, default Faiss arithmetic. Evaluate cutoff ties separately.
if rank==0 and P==1 and not a.only:
 import faiss
 for threads in [1,4]:
  faiss.omp_set_num_threads(threads);st=time.perf_counter();index=faiss.IndexFlatL2(c['d']) if c['metric']=='l2' else faiss.IndexFlatIP(c['d']);index.add(x);prep=time.perf_counter()-st
  ds,ix=index.search(y,11)
  agree=np.mean([len(set(ref_i[j]) & set(ix[j,:10]))/10 for j in range(c['q'])])
  # Cross-library tie handling is allowed only at the tenth score and is reported.
  tie_ok=all(set(map(int,ref_i[j])).issubset(set(map(int,ix[j,:10]))) or (ds[j,9]==ds[j,10] and np.isclose(abs(ref_s[j,9]),abs(ds[j,9]),rtol=2e-5,atol=2e-5)) for j in range(c['q']))
  if not tie_ok:raise RuntimeError(f'Faiss ranking mismatch beyond cutoff tie: {c} recall={agree}')
  vals=[]
  for rep in range(a.reps):
   st=time.perf_counter();it=0
   while time.perf_counter()-st<a.min_ms/1000:index.search(y,10);it+=1
   vals.append((time.perf_counter()-st)/it)
  rows.append(dict(case=c,config={'name':f'faiss_t{threads}','p':1,'t':threads},session=a.session,seed=a.seed,search_samples=vals,prepare_s=prep,faiss_version=faiss.__version__,top10_overlap=agree,cutoff_ties_accepted=bool(agree<1),rank_placement=hosts))
if rank==0:
 out=__import__('pathlib').Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(rows,indent=2))
