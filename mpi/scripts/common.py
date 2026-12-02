import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def execute(args,p=1,expect=0):
 env=os.environ.copy();env.update(OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',OMPI_MCA_pml='ob1',OMPI_MCA_btl='self,sm',UCX_VFS_ENABLE='n',OMP_DYNAMIC='FALSE',OMP_PROC_BIND='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 cmd=['mpirun','--bind-to','none','-n',str(p),sys.executable,str(ROOT/'scripts/run_mpi.py')]+[str(x) for x in args]
 start=time.perf_counter();r=subprocess.run(cmd,text=True,capture_output=True,env=env,timeout=180)
 elapsed=(time.perf_counter()-start)*1000
 if expect==0 and r.returncode!=0:raise RuntimeError(r.stderr+'\n'+r.stdout)
 if expect!=0 and r.returncode==0:raise RuntimeError('negative test unexpectedly succeeded')
 if expect:return {'exit_code':r.returncode,'launcher_wall_ms':elapsed,'stdout':r.stdout,'stderr':r.stderr,'command':cmd}
 result=json.loads(next(s for s in r.stdout.splitlines()[::-1] if s.startswith('{')))
 result.update(launcher_wall_ms=elapsed,command=cmd,stderr=r.stderr)
 return result
