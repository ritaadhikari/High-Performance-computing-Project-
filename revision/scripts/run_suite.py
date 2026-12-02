#!/usr/bin/env python3
import argparse,os,sys,subprocess,json,random,time,platform,socket,hashlib
from pathlib import Path
from design import ROOT,CASES
p=argparse.ArgumentParser();p.add_argument('--sessions',type=int,default=3);p.add_argument('--output',default='linux_controlled');p.add_argument('--quick',action='store_true');p.add_argument('--require-multiple-hosts',action='store_true');p.add_argument('--mpirun',default='mpirun');p.add_argument('--hostfile');p.add_argument('--only-local',action='store_true');a=p.parse_args()
out=ROOT/'results'/a.output;out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update(OMP_DYNAMIC='FALSE',OMP_PROC_BIND='FALSE',OMP_WAIT_POLICY='PASSIVE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',UCX_VFS_ENABLE='n')
if os.geteuid()==0:env.update(OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
if not a.hostfile:env.update(OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,sm')
if a.require_multiple_hosts and not a.hostfile:raise SystemExit('Provide --hostfile with at least two physical computers; local ranks are not nodes.')
# This file records visible allocation, not a claim of dedicated CPUs.
meta={'platform':platform.platform(),'hostname':socket.gethostname(),'affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,'env':{k:v for k,v in env.items() if k.startswith(('OMP_','OMPI_MCA','OPENBLAS','MKL_'))},'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'load_start':os.getloadavg(),'hostfile':a.hostfile,'physical_multi_node_required':a.require_multiple_hosts,'source_sha256':hashlib.sha256((ROOT/'src/kernel.cpp').read_bytes()).hexdigest()}
for name,path in [('cpu_governor','/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),('frequency_khz','/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),('cpu_allocation_limit','/sys/fs/cgroup/cpu.max')]:
 try:meta[name]=Path(path).read_text().strip()
 except OSError:meta[name]='not exposed'
(out/'environment.json').write_text(json.dumps(meta,indent=2))
cases=CASES[:1] if a.quick else CASES;seeds=[42] if a.quick else [42,123]
start=time.monotonic();jobs=[]
for session in range(1,a.sessions+1):
 order=[(c,s,P) for c in cases for s in seeds for P in ([1] if a.only_local else [1,2,4])];random.Random(89071+session).shuffle(order)
 for c,seed,P in order:
  dest=out/f's{session}_{c["name"]}_seed{seed}_p{P}.json'
  jobs.append({'session':session,'case':c['name'],'seed':seed,'p':P,'file':dest.name})
(out/'schedule.json').write_text(json.dumps(jobs,indent=2))
for i,j in enumerate(jobs):
 dest=out/j['file']
 if dest.exists():continue
 cmd=[a.mpirun,'--bind-to','none','-n',str(j['p'])]
 if a.hostfile:cmd+=['--hostfile',a.hostfile]
 cmd += [sys.executable,str(ROOT/'scripts/worker.py'),'--case',j['case'],'--seed',str(j['seed']),'--session',str(j['session']),'--output',str(dest)]
 t=time.monotonic();r=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (out/(dest.stem+'.log')).write_text(r.stdout)
 if r.returncode:raise SystemExit(f'FAILED {dest.name}\n{r.stdout[-5000:]}')
 rows=json.loads(dest.read_text())
 if a.require_multiple_hosts and j['p']>1 and len({x['host'] for x in rows[0]['rank_placement']})<2:raise SystemExit('STOP: MPI ranks did not span two hosts; no multi-node claim permitted.')
 (out/(dest.stem+'.launch.json')).write_text(json.dumps({'wall_s':time.monotonic()-t,'command':cmd,'load_after':os.getloadavg()}))
 if i%12==0 or i==len(jobs)-1:print(f'{i+1}/{len(jobs)} blocks; elapsed {time.monotonic()-start:.1f}s',flush=True)
meta.update(end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),load_end=os.getloadavg(),status='PASS',blocks=len(jobs));(out/'environment.json').write_text(json.dumps(meta,indent=2));print('PASS',out)
