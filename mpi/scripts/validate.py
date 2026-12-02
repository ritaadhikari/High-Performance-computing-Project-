import json,shutil
from pathlib import Path
from common import ROOT,execute
out=ROOT/'results/validation';out.mkdir(parents=True,exist_ok=True);checks=[]
methods=['row','dim_tile','simd_tile','omp_query','omp_database','omp_query_simd','omp_database_simd']
for fixture in ['random','ties','signed']:
 for i,m in enumerate(methods):
  p=[1,2,4][i%3];t=2 if m.startswith('omp_') else 1
  r=execute(['--n',103,'--d',17,'--q',3,'--b',16,'--threads',t,'--method',m,'--build','simd' if 'simd' in m else 'scalar','--fixture',fixture,'--min-ms',1,'--reps',3],p)
  checks.append(r)
for n,p,k in [(13,4,10),(3,4,3)]:
 checks.append(execute(['--n',n,'--k',k,'--d',7,'--q',2,'--b',8,'--method','omp_database_simd','--threads',2,'--min-ms',1,'--reps',3],p))
base=['--n',1024,'--d',17,'--q',2,'--b',16,'--threads',2,'--batches',6,'--reps',3,'--min-ms',1]
control=execute(base,2);restart=[]
for interval in [1,2,4]:
 cp=out/f'checkpoint_k{interval}.json'
 failed=execute(base+['--checkpoint',cp,'--interval',interval,'--stop-after',5],2,expect=75)
 before=json.loads(cp.read_text());shutil.copy2(cp,out/f'interrupted_k{interval}.json')
 resumed=execute(base+['--checkpoint',cp,'--interval',interval,'--resume'],2)
 assert resumed['results_checksum']==control['results_checksum']
 assert resumed['resumed_from']==5//interval*interval
 restart.append({'interval':interval,'checkpoint_completed':before['payload']['completed'],'lost_batches':5-before['payload']['completed'],'failure':failed,'restart':resumed})
# Reject altered result content and mismatching workload before any resumed work.
cp=out/'bad_checksum.json';bad=json.loads((out/'checkpoint_k1.json').read_text());bad['payload']['history'][0]['ids'][0][0]+=1;cp.write_text(json.dumps(bad))
negative=[execute(base+['--checkpoint',cp,'--resume'],2,expect=2)]
negative.append(execute(base+['--checkpoint',out/'checkpoint_k1.json','--seed',123,'--resume'],2,expect=2))
for needle,res in zip(['checksum mismatch','configuration mismatch'],negative):assert needle in res['stderr']
result={'status':'PASS','kernel_checks':len(checks),'checkpoint_restart_checks':len(restart),'negative_checks':len(negative),'kernel_results':checks,'uninterrupted':control,'restart_results':restart,'negative_results':negative}
(out/'validation.json').write_text(json.dumps(result,indent=2))
print('PASS',len(checks),'distributed correctness cases;',len(restart),'restart cases;',len(negative),'corruption/configuration rejection cases',flush=True)
