#!/usr/bin/env python3
"""Independent audit, session-aware Mac reanalysis, and report data generation."""
import csv,json,hashlib,math,statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];M=R/'experiment_mac';O=R/'overleaf';A=R/'audit'
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(name,head,rows,cols=None):
 n=len(head);cols=cols or ('l'+'r'*(n-1))
 s='\\begin{tabular}{'+cols+'}\n\\toprule\n'+' & '.join(head)+r' \\'+'\n\\midrule\n'
 s+='\n'.join(' & '.join(str(x) for x in row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
 (O/'tables'/name).write_text(s)
def f(x):return f'{float(x):.3f}'
raw=[];audit=[];config=json.loads((M/'config/experiment.json').read_text());expected={(c['id'],m,str(t),str(seed)) for c in config['parent_part1_cases'] for m,ts in config['methods'].items() for t in ts for seed in config['seeds']}
sourcehash=hashlib.sha256((M/'src/parallel_search.cpp').read_bytes()+(M/'Makefile').read_bytes()).hexdigest();confighash=hashlib.sha256((M/'config/experiment.json').read_bytes()).hexdigest()
for session in [1,2,3]:
 folder=M/'results'/f'session_{session:02d}';meta=json.loads((folder/'metadata.json').read_text());rows=read(folder/'raw.csv')
 keys={(x['case_id'],x['method'],x['threads_requested'],x['seed']) for x in rows}
 assert keys==expected and len(rows)==len(expected)==864
 assert hashlib.sha256((folder/'raw.csv').read_bytes()).hexdigest()==meta['raw_sha256']
 assert meta['source_sha256']==sourcehash and meta['config_sha256']==confighash
 for r in rows:
  assert r['status']=='PASS' and int(r['reps'])==7 and int(r['threads_actual'])==int(r['threads_requested'])
  assert math.isfinite(float(r['median_ms'])) and float(r['median_ms'])>0
  if 'simd' in r['method']:assert r['simd_build'].lower()=='true'
  r['session']=session;raw.append(r)
 audit.append({'session':session,'rows':len(rows),'hash_match':True,'power':meta['power_snapshot_at_start'].splitlines()[0],'compiler':meta['compiler'].splitlines()[0]})
lookup={(r['session'],r['seed'],r['case_id'],r['method'],r['threads_requested']):r for r in raw}
groups=defaultdict(list)
for r in raw:groups[(r['case_id'],r['method'],r['threads_requested'])].append(r)
summary=[];session_rows=[];breaks={}
for (case,method,t),rs in sorted(groups.items()):
 times=[float(r['median_ms']) for r in rs];base=[float(lookup[r['session'],r['seed'],case,'row','1']['median_ms'])/float(r['median_ms']) for r in rs]
 within=[float(lookup[r['session'],r['seed'],case,method,'1']['median_ms'])/float(r['median_ms']) for r in rs]
 row={k:rs[0][k] for k in ['case_id','n','d','q','b','method']};row.update(threads=int(t),median_ms=st.median(times),p25_ms=float(np.quantile(times,.25)),p75_ms=float(np.quantile(times,.75)),min_ms=min(times),max_ms=max(times),qps_median=st.median(float(r['qps']) for r in rs),speedup_vs_row1_median=st.median(base),speedup_vs_method1_median=st.median(within),parallel_efficiency_median=st.median(within)/int(t) if method.startswith('omp_') else '',conversion_median_ms=st.median(float(r['conversion_ms']) for r in rs),actual_threads_median=st.median(int(r['threads_actual']) for r in rs));summary.append(row)
 savings=[float(lookup[r['session'],r['seed'],case,'row','1']['median_ms'])-float(r['median_ms']) for r in rs]
 breaks[(case,method,t)]=[math.floor(float(r['conversion_ms'])/s)+1 if s>0 else None for r,s in zip(rs,savings)]
 for session in [1,2,3]:
  selected=[(r,b,w) for r,b,w in zip(rs,base,within) if r['session']==session]
  session_rows.append(dict(case_id=case,method=method,threads=int(t),session=session,median_ms=st.median(float(r['median_ms']) for r,b,w in selected),speedup=st.median(b for r,b,w in selected),scaling=st.median(w for r,b,w in selected)))
old=read(M/'results/analysis/performance_summary.csv');oldmap={(r['case_id'],r['method'],int(r['threads'])):r for r in old};max_error=0
for r in summary:
 original=oldmap[r['case_id'],r['method'],r['threads']]
 for k in ['median_ms','p25_ms','p75_ms','min_ms','max_ms','qps_median','speedup_vs_row1_median','speedup_vs_method1_median','conversion_median_ms']:
  error=abs(float(original[k])-float(r[k]));max_error=max(max_error,error);assert error<=1e-8*max(1,abs(float(original[k])))
write(A/'mac_recomputed_summary.csv',summary);write(A/'mac_session_summary.csv',session_rows)
(A/'verification.json').write_text(json.dumps({'status':'PASS_DATA_WITH_POWER_LIMITATION','jobs':len(raw),'summary_rows':len(summary),'maximum_numeric_difference':max_error,'source_makefile_sha256':sourcehash,'config_sha256':confighash,'sessions':audit,'limitation':'Session 1 AC; sessions 2 and 3 battery. Original analyzer did not enforce its power-condition instructions. Pooled values are descriptive only. Seven individual window samples were not retained by the original program.'},indent=2))
S={(r['case_id'],r['method'],r['threads']):r for r in summary};cases=config['parent_part1_cases']
table('cases.tex',['ID','$N$','$d$','$Q$','$B$'],[[i+1,c['n'],c['d'],c['q'],c['b']] for i,c in enumerate(cases)])
ct=[]
for i,c in enumerate(cases):
 row=S[c['id'],'row',1];db=S[c['id'],'omp_database_simd',10];qu=S[c['id'],'omp_query_simd',10]
 ct.append([i+1,f(row['median_ms']),f(db['median_ms']),f(qu['median_ms']),f"{db['speedup_vs_row1_median']:.2f}",f"{qu['speedup_vs_row1_median']:.2f}"])
table('mac_cases.tex',['ID','Row ms','DB+S ms','Q+S ms','DB+S $S$','Q+S $S$'],ct)
methods=['omp_database','omp_query','omp_database_simd','omp_query_simd'];labels=['DB','Query','DB+SIMD','Query+SIMD']
power=[]
for session in [1,2,3]:
 vals=[st.median(r['speedup'] for r in session_rows if r['session']==session and r['method']==m and r['threads']==10) for m in methods]
 power.append([session,'AC' if session==1 else 'Battery']+[f'{v:.2f}' for v in vals])
table('power.tex',['Session','Power']+labels,power)
case='n16384_d384_q8_b64';v=[]
for method,t,label in [('row',1,'Row'),('dim_tile',1,'Tile'),('simd_tile',1,'SIMD tile'),('omp_database',10,'DB'),('omp_query',10,'Query'),('omp_database_simd',10,'DB+SIMD'),('omp_query_simd',10,'Query+SIMD')]:
 r=S[case,method,t];v.append([label,t,f(r['median_ms']),f(r['p25_ms'])+'--'+f(r['p75_ms']),f'{r["qps_median"]:.1f}'])
table('variability.tex',['Method','$T$','Median ms','P25--P75 ms','QPS'],v)
layout=[]
for case,method,t in [('n1024_d128_q1_b64','simd_tile',1),('n16384_d384_q8_b64','omp_query_simd',10),('n1000000_d128_q1_b64','omp_database_simd',10)]:
 r=S[case,method,t];b=breaks[(case,method,str(t))];layout.append([r['n'],r['q'],f(S[case,'row',1]['median_ms']),f(r['median_ms']),f(r['conversion_median_ms']),str(st.median(b)),f'{min(b)}--{max(b)}'])
table('conversion.tex',['$N$','$Q$','Row ms','Search ms','Build ms','Median $R$','Range $R$'],layout)
eff=[]
for q in [1,8]:
 for t in [1,2,4,6,8,10]:
  db=S[f'n16384_d384_q{q}_b64','omp_database_simd',t];qu=S[f'n16384_d384_q{q}_b64','omp_query_simd',t]
  eff.append([q,t,f"{db['speedup_vs_method1_median']:.2f}",f"{100*db['parallel_efficiency_median']:.1f}\\%",f"{qu['speedup_vs_method1_median']:.2f}",f"{100*qu['parallel_efficiency_median']:.1f}\\%"])
table('mac_efficiency.tex',['$Q$','$T$','DB+S $S_t$','DB+S $E_t$','Q+S $S_t$','Q+S $E_t$'],eff)
# Graphics: only measured case sweeps; error ranges are time quartiles, not intervals for a mean.
colors=['#0072B2','#D55E00','#009E73','#CC79A7']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(10.0,2.8),layout='constrained')
for ax,q in zip(axes,[1,8,32]):
 case=f'n16384_d384_q{q}_b64'
 for m,label,color in zip(methods,labels,colors):ax.plot([1,2,4,6,8,10],[S[case,m,t]['speedup_vs_method1_median'] for t in [1,2,4,6,8,10]],'-o',label=label,color=color,ms=3)
 ax.set(title=f'Q = {q}',xlabel='Threads',ylabel='Within-method speedup');ax.grid(alpha=.2);ax.set_xticks([1,2,4,6,8,10])
axes[-1].legend(fontsize=7);fig.savefig(O/'figures/mac_scaling.png',dpi=220);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(7,5.4),layout='constrained')
sweeps=[('n',{'d':128,'q':1,'b':64}),('d',{'n':16384,'q':8,'b':64}),('q',{'n':16384,'d':384,'b':64}),('b',{'n':16384,'d':384,'q':8})]
for ax,(param,fixed) in zip(axes.flat,sweeps):
 cc=sorted([c for c in cases if all(c[k]==v for k,v in fixed.items())],key=lambda c:c[param])
 for m,label,color in zip(methods[-2:],labels[-2:],colors[-2:]):ax.plot([c[param] for c in cc],[S[c['id'],m,10]['speedup_vs_row1_median'] for c in cc],'-o',label=label,color=color,ms=4)
 ax.set(xlabel=param.upper(),ylabel='Speedup over row',title=', '.join(f'{k.upper()}={v:,}' for k,v in fixed.items()));ax.grid(alpha=.2);ax.set_xscale('log',base=2 if param=='b' else 10);ax.legend(fontsize=7)
fig.savefig(O/'figures/mac_sweeps.png',dpi=220);plt.close(fig)
# Comparison by power/session; seeds pair only within a session.
fig,ax=plt.subplots(figsize=(5.5,2.6),layout='constrained');x=np.arange(4)
for j,(session,color) in enumerate(zip([1,2,3],['#0072B2','#E69F00','#CC79A7'])):ax.bar(x+(j-1)*.24,[float(v) for v in power[j][2:]],width=.24,color=color,label=f'Session {session} ({"AC" if session==1 else "battery"})')
ax.set_xticks(x,labels);ax.set_ylabel('Median case speedup (T=10)');ax.legend(fontsize=7);fig.savefig(O/'figures/mac_sessions.png',dpi=220);plt.close(fig)
print(json.dumps({'mac_audit':'PASS with mixed-power limitation','rows':len(raw),'max_numeric_difference':max_error,'power_table':power,'conversion_table':layout},indent=2))
