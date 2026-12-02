#!/usr/bin/env python3
import csv,json,statistics,sys,os,platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from design import ROOT,CASES,CONFIGS
PAPER=ROOT.parent/'overleaf';F=PAPER/'revised_figures';T=PAPER/'revised_tables';F.mkdir(exist_ok=True);T.mkdir(exist_ok=True)
A=ROOT/'results/analysis'
def csvread(name):return list(csv.DictReader((A/name).open()))
m=csvread('measurements.csv');ev=csvread('selector_evaluation.csv');ab=csvread('ablation.csv');ph=csvread('scaling_phases.csv');pred=csvread('prediction_errors.csv');s=json.loads((A/'summary.json').read_text())
labels={c['name']:'H'+str(i+1) for i,c in enumerate([c for c in CASES if c['split']=='test'])};labels.update({c['name']:'S'+str(i+1) for i,c in enumerate([c for c in CASES if c['split']=='public'])})
short={c['name']:f'C{i+1}' for i,c in enumerate(CONFIGS)}
def table(name,columns,rows,fmt=None):
 text='\\begin{tabular}{'+(fmt or 'l'*len(columns))+'}\\toprule\n'+' & '.join(columns)+' \\\\\\midrule\n'
 text+='\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n';(T/(name+'.tex')).write_text(text)
r=s['selector']['R8'];(T/'numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in {'RegretEight':f"{r['median_regret']*100:.1f}\\%",'StaticEight':f"{r['median_static_speedup_with_decision']:.4f}$\\times$",'DecisionUs':f"{r['median_decision_us']:.2f}",'KernelRows':f"{s['kernel_rows']:,}"}.items()))
table('configs',['ID','Layout','SIMD','Division','$P$','$T$'],[[short[c['name']],c['layout'],'4 lanes' if c['simd'] else 'scalar',c['division'],c['p'],c['t']] for c in CONFIGS], 'llllrr')
table('train',['Shape','$N$','$d$','$Q$'],[[str(i+1),f"{c['n']:,}",c['d'],c['q']] for i,c in enumerate(CASES[:8])], 'lrrr')
table('heldout',['ID','$N$','$d$','$Q$','Data'],[[labels[c['name']],f"{c['n']:,}",c['d'],c['q'],'SIFT' if c['split']=='public' else 'synthetic'] for c in CASES if c['name'] in labels], 'lrrrl')
table('selector',['Policy','Top 1','Within 5\\%','Med. regret','Max. regret'],[[key,f"{v['top1_accuracy']*100:.0f}\\%",f"{v['within5_accuracy']*100:.0f}\\%",f"{v['median_regret']*100:.1f}\\%",f"{v['max_regret']*100:.1f}\\%"] for key,v in s['selector'].items()], 'lrrrr')
table('model',['Policy','Median error','Static ratio$^*$','Decision'],[[key,f"{v['median_prediction_relative_error']*100:.1f}\\%",f"{v['median_static_speedup_with_decision']:.4f}",f"{v['median_decision_us']:.2f} $\\mu$s"] for key,v in s['selector'].items()], 'lrrr')
table('decisions',['Case','Chosen','Oracle','Total (ms)','Regret'],[[labels[e['case']],short[e['chosen']],short[e['oracle']],f"{float(e['selected_s'])*1000:.3f}",f"{float(e['regret'])*100:.1f}\\%"] for e in ev if e['policy']=='R8'],'lllrr')
table('ablation',['Case','Row/V4','Tile/scalar','Combined'],[[labels[z['case']],f"{float(z['row_simd_gain']):.2f}",f"{float(z['layout_scalar_gain']):.2f}",f"{float(z['combined_gain']):.2f}"] for z in ab if z['case'] in labels], 'lrrr')
comp=[]
for case in labels:
 rr=[x for x in m if x['case']==case];ours=min([x for x in rr if not x['method'].startswith('faiss')],key=lambda x:float(x['median_s']));faiss=min([x for x in rr if x['method'].startswith('faiss')],key=lambda x:float(x['median_s']))
 comp.append([labels[case],short[ours['method']],f"{float(ours['median_s'])*1000:.3f}",faiss['method'][-1],f"{float(faiss['median_s'])*1000:.3f}",f"{float(faiss['median_s'])/float(ours['median_s']):.2f}"])
table('faiss',['Case','Ours','ms','Faiss $T$','ms','F/O'],comp,'llrrrr')
selected=[x for x in ph if x['case'] in ['test3','train7','sift65536q8']]
table('phases',['Case','$P$','Bcast','Scan','Select','Gather','Merge','Total'],[[{'test3':'H3','train7':'Cal. 7','sift65536q8':'S4'}[z['case']],z['p']]+[f"{float(z[k+'_ms']):.3f}" for k in ['bcast','scan','selection','gather_wait','root_merge','search']] for z in selected],'lrrrrrrr')
# Weak scaling uses paired session/seed reference times.
wr=[json.loads(f.read_text())[0] for f in (ROOT/'results/linux_weak').glob('s*_p*.json')];wt=[]
for P in [1,2,4]:
 rr=[r for r in wr if r['config']['p']==P];times=[np.median([w['search'] for w in r['windows']]) for r in rr];eff=[]
 for r,v in zip(rr,times):
  ref=next(z for z in wr if z['session']==r['session'] and z['seed']==r['seed'] and z['config']['p']==1);eff.append(np.median([w['search'] for w in ref['windows']])/v)
 wt.append([P,f'{65536*P:,}',f'{np.median(times)*1000:.3f}',f'{np.median(eff)*100:.1f}\\%',f"{np.median([r['prepare_s'] for r in rr])*1000:.3f}"])
table('weak',['$P$','$N$','Search ms','Efficiency','Prepare ms'],wt,'rrrrr')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'})
colors=['#2563a6','#d98527','#218779','#8b5da8']
fig,ax=plt.subplots(figsize=(6.7,2.8));zs=[z for z in ab if z['case'] in labels];xx=np.arange(len(zs))
for j,(field,label) in enumerate([('row_simd_gain','Row SIMD'),('layout_scalar_gain','Tile scalar'),('combined_gain','Tile SIMD')]):ax.bar(xx+(j-1)*.25,[float(z[field]) for z in zs],.23,label=label,color=colors[j])
ax.axhline(1,color='#444',lw=.8);ax.set_xticks(xx,[labels[z['case']] for z in zs]);ax.set_ylabel('Speedup over row/scalar');ax.legend(ncol=3,frameon=False);fig.tight_layout();fig.savefig(F/'ablation.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(6.7,2.8))
for j,key in enumerate(['R1','R8','R64','cached']):
 rr=[e for e in ev if e['policy']==key];axes[0].plot(np.arange(10),[float(e['regret'])*100 for e in rr],marker='o',ms=3,label=key,color=colors[j]);pp=[e for e in pred if e['policy']==key];axes[1].scatter([float(e['actual_s'])*1000 for e in pp],[float(e['predicted_s'])*1000 for e in pp],s=7,alpha=.55,color=colors[j],label=key)
axes[0].set_xticks(range(10),[labels[e['case']] for e in rr],rotation=45);axes[0].set_ylabel('Regret (%)');axes[0].legend(frameon=False,fontsize=7,ncol=2)
axes[1].set_xscale('log');axes[1].set_yscale('log');lims=[.01,1e4];axes[1].plot(lims,lims,'k--',lw=.7);axes[1].set_xlabel('Observed total (ms)');axes[1].set_ylabel('Predicted total (ms)');fig.tight_layout();fig.savefig(F/'selector.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.3,2.7));r=[e for e in ev if e['policy']=='R8'];xx=np.arange(len(r));ax.plot(xx,[float(z['static_speedup']) for z in r],linestyle='none',marker='o',ms=4,label='Before decision',color=colors[0]);ax.plot(xx,[float(z['static_speedup_with_decision']) for z in r],linestyle='none',marker='x',ms=5,label='With decision',color=colors[1]);ax.set_xticks(xx,[labels[z['case']] for z in r],rotation=45);ax.axhline(1,color='#444',lw=.7);ax.set_ylim(.96,1.008);ax.set_ylabel('Static time / selector time');ax.legend(fontsize=7,frameon=False);fig.tight_layout();fig.savefig(F/'static.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(6.7,2.8))
for case,col in [('test3',colors[0]),('train7',colors[1]),('sift65536q8',colors[2])]:
 rr=[z for z in ph if z['case']==case];axes[0].plot([int(z['p']) for z in rr],[float(z['speedup']) for z in rr],marker='o',label={'test3':'H3: Q=1','train7':'Cal.7: Q=8','sift65536q8':'S4: Q=8'}[case],color=col)
axes[0].plot([1,2,4],[1,2,4],'k--',lw=.8,label='Linear');axes[0].set_xticks([1,2,4]);axes[0].set_xlabel('MPI ranks on one host');axes[0].set_ylabel('Paired strong-scaling speedup');axes[0].legend(fontsize=7,frameon=False)
rr=[z for z in ph if z['case']=='sift65536q8'];bottom=np.zeros(3)
for j,(field,label) in enumerate([('scan_ms','Scan'),('selection_ms','Selection'),('gather_wait_ms','Gather/wait'),('root_merge_ms','Root merge')]):
 vals=np.array([float(z[field]) for z in rr]);axes[1].bar(range(3),vals,bottom=bottom,label=label,color=colors[j]);bottom+=vals
axes[1].set_xticks(range(3),['P=1','P=2','P=4']);axes[1].set_ylabel('S4 phase medians (ms)');axes[1].legend(fontsize=7,frameon=False);fig.tight_layout();fig.savefig(F/'mpi.pdf');plt.close(fig)
# per-session variability for representative candidates
allrows=[]
for f in (ROOT/'results/linux_controlled').glob('s*_seed*_p*.json'):
 if not f.name.endswith('.launch.json'):allrows+=json.loads(f.read_text())
vr=[]
for case in ['test1','test3','sift65536q8']:
 for meth in ['row_scalar_q_p1t1','tile_v4_q_p4t1']:
  vals=[]
  for session in [1,2,3]:
   z=[r for r in allrows if r['case']['name']==case and r['config']['name']==meth and r['session']==session];vals.append(float(np.median([np.median([w['search'] for w in r['windows']]) for r in z]))*1000)
  vr.append([labels[case],short[meth]]+[f'{v:.3f}' for v in vals])
table('sessions',['Case','Method','Session 1','Session 2','Session 3'],vr,'llrrr')
# reuse crossover from median preparation/search; a measured comparison, not refitting.
rr=[r for r in m if r['case']=='sift65536q8'];fig,ax=plt.subplots(figsize=(3.3,2.6));R=np.geomspace(1,128,100)
for j,name in enumerate(['row_v4_q_p1t1','row_v4_q_p4t1','tile_v4_q_p4t1']):
 z=next(z for z in rr if z['method']==name);ax.plot(R,(float(z['prepare_s'])+R*float(z['median_s']))*1000,label=short[name],color=colors[j])
ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Expected batch reuses');ax.set_ylabel('Preparation + search (ms)');ax.legend(frameon=False);fig.tight_layout();fig.savefig(F/'reuse.pdf');plt.close(fig)
print('Generated paper tables and figures')
