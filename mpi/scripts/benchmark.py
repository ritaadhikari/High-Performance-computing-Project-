import json,random,platform,os,subprocess,hashlib,sys
from datetime import datetime,timezone
from pathlib import Path
from common import ROOT,execute
out=ROOT/'results/benchmark';out.mkdir(parents=True,exist_ok=True)
configs=[]
variants=[('row',1,1,'scalar'),('dim_tile',1,1,'scalar'),('dim_tile',1,1,'simd'),('simd_tile',1,1,'simd'),('omp_database_simd',1,2,'simd'),('omp_query_simd',1,2,'simd'),('omp_database_simd',2,1,'simd'),('omp_database_simd',4,1,'simd'),('omp_database_simd',2,2,'simd')]
for q in [1,8]:
 for method,p,t,build in variants:configs.append(dict(sweep='strong',n=65536,d=128,q=q,b=64,method=method,processes=p,threads=t,build=build))
for p in [1,2,4]:configs.append(dict(sweep='weak',n=32768*p,d=128,q=1,b=64,method='omp_database_simd',processes=p,threads=1,build='simd'))
(root_cfg:=ROOT/'benchmark_config.json').write_text(json.dumps({'sessions':[1,2,3],'seeds':[42,123],'reps':5,'min_ms':20,'configs':configs},indent=2))
meta={'created_utc':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'cpu_visible':os.cpu_count(),'affinity':list(os.sched_getaffinity(0)),'processor_record':Path('/proc/cpuinfo').read_text().split('\n\n')[0],'memory_record':Path('/proc/meminfo').read_text(),'mpi_version':subprocess.check_output(['mpirun','--version'],text=True),'compiler':(ROOT/'build/compiler.txt').read_text(),'transport':'Open MPI ob1 / self,sm on one Linux host; binding disabled','notes':'Validation environment, not the user Mac and not a multi-node cluster. No cross-host speedup ratios are used.'}
meta['source_sha256']={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/local_kernel.cpp',ROOT/'scripts/run_mpi.py',ROOT/'build/libhoc_scalar.so',ROOT/'build/libhoc_simd.so',ROOT.parent/'experiment_mac/src/parallel_search.cpp']}
(out/'environment.json').write_text(json.dumps(meta,indent=2));jobs=[]
for session in [1,2,3]:
 jobs_s=[(session,seed,c) for seed in [42,123] for c in configs];random.Random(8100+session).shuffle(jobs_s);jobs+=jobs_s
for index,(session,seed,c) in enumerate(jobs):
 path=out/f'job_{index:03d}.json'
 if path.exists():continue
 args=['--seed',seed,'--reps',5,'--min-ms',20]
 for k in ['n','d','q','b','method','threads','build']:args+=['--'+k,c[k]]
 r=execute(args,c['processes']);r.update(session=session,seed=seed,sweep=c['sweep']);path.write_text(json.dumps(r,indent=2))
 if index%10==0 or index+1==len(jobs):print(f'{index+1}/{len(jobs)} MPI benchmark jobs',flush=True)
# Checkpoint cost: identical six-batch work, three reruns per interval. Normal search still validates each window.
for trial in [1,2,3]:
 for interval in [0,1,2,4]:
  path=out/f'checkpoint_{trial}_{interval}.json'
  if path.exists():continue
  args=['--n',16384,'--d',128,'--q',8,'--b',64,'--threads',1,'--batches',6,'--reps',3,'--min-ms',5,'--interval',interval,'--checkpoint',out/f'cp_{trial}_{interval}.json']
  r=execute(args,2);r.update(trial=trial,interval=interval);path.write_text(json.dumps(r,indent=2))
print('Complete: 126 performance jobs and 12 checkpoint-cost jobs',flush=True)
# Identical one-process/one-thread local method for true strong-scaling ratios.
for session in [1,2,3]:
 for seed in [42,123]:
  for q in [1,8]:
   path=out/f'own_reference_{session}_{seed}_{q}.json'
   if path.exists():continue
   r=execute(['--n',65536,'--d',128,'--q',q,'--b',64,'--threads',1,'--method','omp_database_simd','--build','simd','--seed',seed,'--reps',5,'--min-ms',20],1)
   r.update(session=session,seed=seed,sweep='strong');path.write_text(json.dumps(r,indent=2))
print('Final complete set: 138 performance jobs and 12 checkpoint-cost jobs',flush=True)
