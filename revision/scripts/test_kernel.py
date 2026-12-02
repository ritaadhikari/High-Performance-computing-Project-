#!/usr/bin/env python3
import json,numpy as np
from kernel import Kernel,generate
from design import ROOT
checks=0
for n,d,q,b in [(17,7,3,5),(129,33,8,16),(3,4,1,64),(257,128,4,64)]:
 for fixture in [0,1,2]:
  x=generate(n,d,42,fixture);y=generate(q,d,123,fixture,True)
  for metric in ['ip','l2']:
   ref=Kernel(x,y,dict(t=1,layout='row',simd=0,division='query'),b,metric);ref.run();s,i=ref.answer()
   for layout in ['row','tile']:
    for simd in [0,1]:
     for t in [1,2,4]:
      for a in ['query','database']:
       k=Kernel(x,y,dict(t=t,layout=layout,simd=simd,division=a),b,metric);k.run();ss,ii=k.answer()
       assert np.array_equal(i,ii) and np.array_equal(s.view('uint32'),ss.view('uint32')),(n,d,q,b,fixture,metric,layout,simd,t,a)
       assert k.actual_threads()==t
       k.close();checks+=1
   ref.close()
res={'status':'PASS','exact_score_and_id_checks':checks,'fixtures':['random','ties','signed'],'metrics':['ip','l2'],'includes_short_blocks':True,'includes_n_less_than_k':True}
(ROOT/'results/kernel_correctness.json').write_text(json.dumps(res,indent=2));print(res)
