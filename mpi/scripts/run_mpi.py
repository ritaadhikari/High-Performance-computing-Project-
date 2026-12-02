#!/usr/bin/env python3
"""MPI orchestration of the original C++/OpenMP kernel; atomic batch checkpoint/restart."""
import argparse,ctypes as C,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import mpi4py
mpi4py.rc.thread_level='funneled'
from mpi4py import MPI
from kernel import Kernel,fp,FP
comm=MPI.COMM_WORLD;rank=comm.rank;p=comm.size
start=time.perf_counter()
def atomic(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
 fd=os.open(str(path.parent),os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__)
 for name,default in [('n',65536),('d',128),('q',1),('b',64),('k',10),('threads',1),('seed',42),('reps',5),('batches',1),('interval',1),('stop-after',0)]:a.add_argument('--'+name,type=int,default=default)
 a.add_argument('--min-ms',type=float,default=20);a.add_argument('--method',default='omp_database_simd',choices=['row','dim_tile','simd_tile','omp_database','omp_query','omp_database_simd','omp_query_simd'])
 a.add_argument('--build',choices=['scalar','simd'],default='simd');a.add_argument('--fixture',choices=['random','ties','signed'],default='random')
 a.add_argument('--checkpoint');a.add_argument('--resume',action='store_true');a.add_argument('--output');o=a.parse_args()
 if min(o.n,o.d,o.q,o.b,o.k,o.threads,o.reps,o.batches)<1 or o.k>o.n or o.min_ms<=0 or o.interval<0:raise ValueError('invalid workload')
 if 'simd' in o.method and o.build!='simd':raise ValueError('SIMD method requires SIMD build')
 config={k:getattr(o,k) for k in ['n','d','q','b','k','threads','seed','batches','method','build','fixture']};config['processes']=p
 completed=0;history=[]
 if rank==0 and o.resume:
  if not o.checkpoint:raise ValueError('resume needs checkpoint')
  cp=json.loads(Path(o.checkpoint).read_text());payload=cp['payload']
  if cp['sha256']!=digest(payload):raise ValueError('checkpoint checksum mismatch')
  if payload['config']!=config:raise ValueError('checkpoint configuration mismatch')
  completed=payload['completed'];history=payload['history']
  if not 0<=completed<=o.batches or len(history)!=completed:raise ValueError('checkpoint batch count invalid')
 completed=comm.bcast(completed,root=0);resumed=completed
 sizes=np.array([o.n//p+(r<o.n%p) for r in range(p)],dtype=np.int64);offsets=np.r_[0,np.cumsum(sizes)[:-1]]
 local=np.empty((sizes[rank],o.d),dtype=np.float32);qs=np.zeros((o.q,o.d),dtype=np.float32)
 # Generate with the archived C++ generator. The temporary kernel contains no database rows.
 generator=Kernel(np.empty((0,o.d),dtype=np.float32),qs,o.b,o.k,1,'row','scalar')
 db=np.empty((o.n,o.d),dtype=np.float32) if rank==0 else None
 if rank==0:generator.generate(db,o.seed,o.fixture)
 comm.Scatterv([db,sizes*o.d,offsets*o.d,MPI.FLOAT] if rank==0 else None,local,root=0)
 kernel=Kernel(local,qs,o.b,o.k,o.threads,o.method,o.build)
 reference=Kernel(db,qs,o.b,o.k,1,'row','scalar') if rank==0 else None
 conversion=comm.reduce(kernel.lib.hoc_conversion(kernel.ptr),op=MPI.MAX,root=0)
 setup=comm.reduce((time.perf_counter()-start)*1000,op=MPI.MAX,root=0)
 recv_scores=np.empty((p,o.q,o.k),dtype=np.float32) if rank==0 else None
 recv_ids=np.empty((p,o.q,o.k),dtype=np.uint64) if rank==0 else None
 last=None;ref=None
 def distributed():
  nonlocal last
  comm.Barrier();t0=time.perf_counter();comm.Bcast(qs,root=0);kernel.query(qs);t1=time.perf_counter()
  kernel.run();t2=time.perf_counter();scores,ids=kernel.answers(int(offsets[rank]));comm.Gather(scores,recv_scores,root=0);comm.Gather(ids,recv_ids,root=0);t3=time.perf_counter()
  if rank==0:
   si=recv_scores.transpose(1,0,2).reshape(o.q,-1);ii=recv_ids.transpose(1,0,2).reshape(o.q,-1)
   order=np.lexsort((ii,-si),axis=1)[:,:o.k];last=(np.take_along_axis(si,order,axis=1),np.take_along_axis(ii,order,axis=1))
  t4=time.perf_counter();v=np.array([t1-t0,t2-t1,t3-t2,t4-t3,t4-t0])*1000;out=np.empty(5)
  comm.Reduce(v,out,op=MPI.MAX,root=0);return out
 def check():
  if rank==0 and (not np.array_equal(last[1],ref[1]) or not np.array_equal(last[0].view(np.uint32),ref[0].view(np.uint32))):raise RuntimeError('exact top-10 mismatch')
 samples=[];phases=np.zeros(4);calls=0;checkpoint_ms=0;writes=0;batch_work=[]
 for batch in range(completed,o.batches):
  if rank==0:
   generator.generate(qs,(o.seed^((batch+1)*0x9e3779b97f4a7c15))&((1<<64)-1),o.fixture,True)
   reference.query(qs);reference.run();ref=tuple(a.copy() for a in reference.answers())
  warm=distributed();check();loops=comm.bcast(max(1,min(10000,math.ceil(o.min_ms/max(warm[4],1e-9)))) if rank==0 else None)
  batch_samples=[]
  for _ in range(o.reps):
   total=0
   for __ in range(loops):
    t=distributed()
    if rank==0:total+=t[4];phases+=t[:4];calls+=1
   check()
   if rank==0:samples.append(total/loops);batch_samples.append(total/loops)
  completed=batch+1
  if rank==0:
   history.append({'ids':last[1].tolist(),'score_bits':last[0].view(np.uint32).tolist()});batch_work.append(float(np.median(batch_samples)))
   if o.checkpoint and o.interval>0 and (completed%o.interval==0 or completed==o.batches):
    tick=time.perf_counter();payload={'version':1,'config':config,'completed':completed,'history':history}
    atomic(o.checkpoint,{'payload':payload,'sha256':digest(payload)});checkpoint_ms+=(time.perf_counter()-tick)*1000;writes+=1
  comm.Barrier()
  if o.stop_after==completed:
   if rank==0:print('INJECTED INTERRUPTION after completed batch',completed,flush=True)
   comm.Abort(75)
 if rank==0:
  med=float(np.median(samples)) if samples else 0
  result=dict(config,status='PASS',reps=o.reps,minimum_window_ms=o.min_ms,resumed_from=resumed,completed=completed,
    median_ms=med,p25_ms=float(np.quantile(samples,.25)) if samples else 0,p75_ms=float(np.quantile(samples,.75)) if samples else 0,
    samples_ms=samples,qps=1000*o.q/med if med else 0,conversion_max_rank_ms=conversion,setup_max_rank_ms=setup,
    mean_phase_max_rank_ms=(phases/max(calls,1)).tolist(),checkpoint_write_ms=checkpoint_ms,checkpoint_writes=writes,
    results_checksum=digest(history),app_elapsed_root_ms=(time.perf_counter()-start)*1000,batch_search_medians_ms=batch_work,
    actual_local_threads=kernel.lib.hoc_threads(kernel.ptr),timing_note='Maximum rank elapsed; excludes entry barrier and timing reduction; includes query broadcast/copy, local scan, pack/gather, root merge.')
  if o.output:atomic(o.output,result)
  print(json.dumps(result),flush=True)
 kernel.close();generator.close()
 if reference:reference.close()
if __name__=='__main__':
 try:main()
 except Exception as e:
  print(f'ERROR rank {rank}: {e}',file=sys.stderr,flush=True);comm.Abort(2)
