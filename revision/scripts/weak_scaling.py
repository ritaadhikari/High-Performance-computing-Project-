#!/usr/bin/env python3
import os,subprocess,sys,time,json,random,argparse
from design import ROOT
p=argparse.ArgumentParser();p.add_argument('--hostfile');p.add_argument('--output',default='linux_weak');a=p.parse_args();out=ROOT/'results'/a.output;out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update(OMP_DYNAMIC='FALSE',OMP_WAIT_POLICY='PASSIVE',OPENBLAS_NUM_THREADS='1',UCX_VFS_ENABLE='n')
if not a.hostfile:env.update(OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,sm')
if os.geteuid()==0:env.update(OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
order=[]
for session in [1,2,3]:
 jobs=[(session,seed,P) for seed in [42,123] for P in [1,2,4]];random.Random(200+session).shuffle(jobs);order+=jobs
(out/'schedule.json').write_text(json.dumps(order))
for session,seed,P in order:
 dest=out/f's{session}_seed{seed}_p{P}.json';cmd=['mpirun','--bind-to','none','-n',str(P)]
 if a.hostfile:cmd+=['--hostfile',a.hostfile]
 cmd += [sys.executable,str(ROOT/'scripts/worker.py'),'--case','train7','--n',str(65536*P),'--seed',str(seed),'--session',str(session),'--only',f'tile_v4_q_p{P}t1','--output',str(dest)]
 r=subprocess.run(cmd,env=env,capture_output=True,text=True);(out/(dest.stem+'.log')).write_text(r.stdout+r.stderr)
 if r.returncode:raise SystemExit(r.stderr)
 if a.hostfile and P>1 and len({r['host'] for r in json.loads(dest.read_text())[0]['rank_placement']})<2:raise SystemExit('Not multi-node; test invalid as network evidence.')
 print(dest.name,flush=True)
print('PASS',out)
