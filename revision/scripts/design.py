from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CONFIGS=[]
def add(p,t,layout,simd,division):
 name=f'{layout}_{"v4" if simd else "scalar"}_{division[0]}_p{p}t{t}'
 CONFIGS.append(dict(name=name,p=p,t=t,layout=layout,simd=simd,division=division))
for layout in ['row','tile']:
 for simd in [0,1]:add(1,1,layout,simd,'query')
for t in [2,4]:
 for a in ['query','database']:add(1,t,'tile',1,a)
for p in [2,4]:
 for l in ['row','tile']:add(p,1,l,1,'query')
for a in ['query','database']:add(2,2,'tile',1,a)
CASES=[]
def case(name,split,n,d,q,b=64,dataset='synthetic'):
 CASES.append(dict(name=name,split=split,n=n,d=d,q=q,b=b,dataset=dataset,metric='l2' if dataset=='sift' else 'ip'))
for i,(n,d,q) in enumerate([(2048,128,1),(8192,128,8),(32768,128,1),(32768,384,8),(8192,768,1),(4096,384,16),(65536,128,8),(16384,768,4)]):case('train'+str(i+1),'train',n,d,q)
for c in list(CASES):
 c2=dict(c);c2['name']+='l2';c2['metric']='l2';CASES.append(c2)
for i,(n,d,q) in enumerate([(4096,128,1),(16384,256,8),(65536,128,1),(8192,384,32),(32768,256,4),(16384,768,8)]):case('test'+str(i+1),'test',n,d,q)
for n in [16384,65536]:
 for q in [1,8]:case(f'sift{n}q{q}','public',n,128,q,dataset='sift')
def inputs(c,seed):
 from kernel import generate
 if c['dataset']=='sift':
  with np.load(ROOT/'data/sift_prefix.npz') as f:
   start=0 if seed==42 else 64
   return np.ascontiguousarray(f['base'][:c['n']]),np.ascontiguousarray(f['query'][start:start+c['q']])
 return generate(c['n'],c['d'],seed),generate(c['q'],c['d'],seed+1000003,query=True)
