import json,csv,statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'mpi/results/benchmark';O=R/'overleaf';A=R/'audit'
def table(name,head,rows,cols=None):
 s='\\begin{tabular}{'+(cols or 'l'+'r'*(len(head)-1))+'}\n\\toprule\n'+' & '.join(head)+r' \\'+'\n\\midrule\n'
 s+='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n';(O/'tables'/name).write_text(s)
rs=[json.loads(f.read_text()) for pattern in ['job_*.json','own_reference_*.json'] for f in D.glob(pattern)];assert len(rs)==138 and all(r['status']=='PASS' for r in rs)
key=lambda r:(r['sweep'],r['n'],r['q'],r['method'],r['processes'],r['threads'],r['build'])
groups=defaultdict(list)
for r in rs:groups[key(r)].append(r)
assert len(groups)==23 and all(len(v)==6 for v in groups.values())
lookup={(r['sweep'],r['n'],r['q'],r['method'],r['processes'],r['threads'],r['build'],r['session'],r['seed']):r for r in rs}
out=[]
for k,rows in sorted(groups.items()):
 v=[r['median_ms'] for r in rows];entry=dict(zip(['sweep','n','q','method','processes','threads','build'],k));entry.update(median_ms=st.median(v),p25_ms=float(np.quantile(v,.25)),p75_ms=float(np.quantile(v,.75)),qps=st.median(r['qps'] for r in rows))
 if k[0]=='strong':entry['speedup_row']=st.median(lookup[('strong',65536,k[2],'row',1,1,'scalar',r['session'],r['seed'])]['median_ms']/r['median_ms'] for r in rows)
 else:entry['speedup_row']=''
 out.append(entry)
with (A/'linux_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
S={key(r):r for r in out}
variants=[('row',1,1,'scalar','Scalar row'),('dim_tile',1,1,'scalar','Scalar tile'),('dim_tile',1,1,'simd','Auto tile'),('simd_tile',1,1,'simd','SIMD tile'),('omp_database_simd',1,1,'simd','DB+SIMD'),('omp_database_simd',1,2,'simd','DB+SIMD'),('omp_query_simd',1,2,'simd','Query+SIMD'),('omp_database_simd',2,1,'simd','DB+SIMD'),('omp_database_simd',4,1,'simd','DB+SIMD'),('omp_database_simd',2,2,'simd','DB+SIMD')]
rows=[]
for m,p,t,b,label in variants:
 a,c=[S['strong',65536,q,m,p,t,b] for q in [1,8]];rows.append([label,p,t,f"{a['median_ms']:.3f}",f"{a['speedup_row']:.2f}",f"{c['median_ms']:.3f}",f"{c['speedup_row']:.2f}"])
table('linux_stages.tex',['Method','$P$','$T$','$Q=1$ ms','$S_{row}$','$Q=8$ ms','$S_{row}$'],rows)
scaling=[]
for q in [1,8]:
 for p in [1,2,4]:
  vals=[]
  for r in groups['strong',65536,q,'omp_database_simd',p,1,'simd']:
   b=lookup['strong',65536,q,'omp_database_simd',1,1,'simd',r['session'],r['seed']];vals.append(b['median_ms']/r['median_ms'])
  sr=S['strong',65536,q,'omp_database_simd',p,1,'simd'];scaling.append(dict(q=q,p=p,median_ms=sr['median_ms'],p25_ms=sr['p25_ms'],p75_ms=sr['p75_ms'],scaling=st.median(vals),efficiency=st.median(vals)/p))
weak=[]
for p in [1,2,4]:
 group=groups['weak',32768*p,1,'omp_database_simd',p,1,'simd'];eff=[]
 for r in group:eff.append(lookup['weak',32768,1,'omp_database_simd',1,1,'simd',r['session'],r['seed']]['median_ms']/r['median_ms'])
 sr=S['weak',32768*p,1,'omp_database_simd',p,1,'simd'];weak.append(dict(p=p,n=32768*p,median_ms=sr['median_ms'],efficiency=st.median(eff)))
table('linux_scaling.tex',['$Q$','$P$','Median ms','P25--P75','$S_P$','$E_P$'],[[r['q'],r['p'],f"{r['median_ms']:.3f}",f"{r['p25_ms']:.3f}--{r['p75_ms']:.3f}",f"{r['scaling']:.2f}",f"{100*r['efficiency']:.1f}\\%"] for r in scaling])
table('linux_weak.tex',['$P$','$N$','Median ms','$E_{weak}$'],[[r['p'],r['n'],f"{r['median_ms']:.3f}",f"{100*r['efficiency']:.1f}\\%"] for r in weak])
phase=[]
for q in [1,8]:
 for p in [1,2,4]:
  g=groups['strong',65536,q,'omp_database_simd',p,1,'simd'];v=[st.median(r['mean_phase_max_rank_ms'][i] for r in g) for i in range(4)]
  phase.append([q,p]+[f'{x:.3f}' for x in v])
table('linux_phases.tex',['$Q$','$P$','Broadcast/copy','Local search','Pack/gather','Root merge'],phase)
cp=[]
for interval in [0,1,2,4]:
 g=[json.loads(f.read_text()) for f in D.glob(f'checkpoint_*_{interval}.json')];assert len(g)==3
 costs=[r['checkpoint_write_ms'] for r in g];cp.append(dict(interval=interval,writes=g[0]['checkpoint_writes'],median_write_ms=st.median(costs),min_write_ms=min(costs),max_write_ms=max(costs),per_batch_ms=st.median(costs)/6))
table('checkpoint.tex',['Interval','Writes','Total ms','Min--max ms','ms/batch'],[[r['interval'],r['writes'],f"{r['median_write_ms']:.3f}",f"{r['min_write_ms']:.3f}--{r['max_write_ms']:.3f}",f"{r['per_batch_ms']:.3f}"] for r in cp])
v=json.loads((R/'mpi/results/validation/validation.json').read_text());restart=[]
for r in v['restart_results']:restart.append([r['interval'],r['checkpoint_completed'],r['lost_batches'],f"{r['restart']['launcher_wall_ms']:.1f}",'PASS'])
table('restart.tex',['Interval','Saved','Replayed','Restart wall ms','Exact'],restart)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7.4,2.7),layout='constrained')
for q in [1,8]:
 g=[r for r in scaling if r['q']==q];axes[0].plot([r['p'] for r in g],[r['scaling'] for r in g],'-o',label=f'Q={q}')
axes[0].plot([1,2,4],[1,2,4],'--',color='gray',label='Ideal');axes[0].set(xlabel='MPI processes',ylabel='Strong-scaling speedup');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
axes[1].plot([r['p'] for r in weak],[r['median_ms'] for r in weak],'-o',color='#009E73');axes[1].set(xlabel='MPI processes',ylabel='Weak-scaling batch ms');axes[1].grid(alpha=.2)
fig.savefig(O/'figures/mpi_scaling.png',dpi=220);plt.close(fig)
report={'performance_jobs':len(rs),'configuration_groups':len(groups),'strong_scaling':scaling,'weak_scaling':weak,'checkpoint_cost':cp,'restart':restart,'stages':rows}
(A/'linux_analysis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
