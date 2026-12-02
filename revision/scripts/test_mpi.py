#!/usr/bin/env python3
import os,json,numpy as np
from mpi4py import MPI
from kernel import Kernel,generate
from design import ROOT
comm=MPI.COMM_WORLD;r=comm.rank;P=comm.size;checks=0
for n,d,q,b in [(3,5,2,4),(17,7,3,5),(257,33,8,64)]:
 for fixture in [0,1,2]:
  x=generate(n,d,42,fixture);y=generate(q,d,123,fixture,True);lo=n*r//P;hi=n*(r+1)//P
  for metric in ['ip','l2']:
   # Independent NumPy reference with explicit dimension order and float32 intermediates.
   scores=np.zeros((q,n),'float32')
   for j in range(d):
    if metric=='ip':scores+=y[:,j,None]*x[None,:,j]
    else:
     diff=x[None,:,j]-y[:,j,None];scores-=diff*diff
   ix=np.array([np.lexsort((np.arange(n),-s))[:min(10,n)] for s in scores]);rs=np.take_along_axis(scores,ix,axis=1)
   for layout in ['row','tile']:
    for simd in [0,1]:
     for t in [1,2]:
      for division in ['query','database']:
       k=Kernel(np.ascontiguousarray(x[lo:hi]),y,dict(t=t,layout=layout,simd=simd,division=division),b,metric);k.run();s,i=k.answer(lo);parts=comm.gather((s,i),root=0);k.close()
       if r==0:
        for j in range(q):
         ss=np.concatenate([v[0][j] for v in parts]);ii=np.concatenate([v[1][j] for v in parts]);order=np.lexsort((ii,-ss))[:min(10,n)]
         assert np.array_equal(ii[order],ix[j]) and np.array_equal(ss[order].view('uint32'),rs[j].view('uint32')),(n,d,q,b,fixture,metric,layout,simd,t,division,P)
        checks+=1
if r==0:
 out={'status':'PASS','p':P,'checks':checks,'reference':'Independent NumPy float32 coordinate-order reference','includes_empty_partitions':P>3}
 (ROOT/'results'/f'mpi_correctness_p{P}.json').write_text(json.dumps(out,indent=2));print(out)
