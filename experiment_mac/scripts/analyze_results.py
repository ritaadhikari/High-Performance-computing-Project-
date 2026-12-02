#!/usr/bin/env python3
"""Validate three Part 2 sessions and create medians, variability, and speedups."""
import argparse, csv, hashlib, json, pathlib, statistics, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config'/'experiment.json').read_text())

def qtile(values,p):
    return statistics.quantiles(values,n=4,method='inclusive')[0 if p==.25 else 2] if len(values)>=2 else values[0]

def read_one(session):
    folder=ROOT/'results'/f'session_{session:02d}'
    meta=json.loads((folder/'metadata.json').read_text())
    if meta.get('status')!='PASS' or meta.get('quick_check'):
        raise ValueError(f'{folder}: not a completed full session')
    rows=list(csv.DictReader((folder/'raw.csv').open(newline='')))
    if len(rows)!=meta.get('jobs_expected'):
        raise ValueError(f'{folder}: expected {meta.get("jobs_expected")} rows, found {len(rows)}')
    if any(r['status']!='PASS' for r in rows):
        raise ValueError(f'{folder}: a timed job did not pass exact top-10 validation')
    return meta,rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sessions',nargs=3,type=int,default=[1,2,3])
    args=ap.parse_args()
    loaded=[read_one(s) for s in args.sessions]
    metas=[x[0] for x in loaded]
    if len({m['source_sha256'] for m in metas})!=1 or len({m['config_sha256'] for m in metas})!=1:
        raise SystemExit('STOP: the sessions used different source code or experiment settings.')
    rows=[]; keys_by_session=[]
    for session,(_,part) in zip(args.sessions,loaded):
        keys=[]
        for r in part:
            for k in ('n','d','q','b','k','seed','threads_requested','threads_actual','reps','loops_per_window'):
                r[k]=int(r[k])
            for k in ('median_ms','p25_ms','p75_ms','min_ms','max_ms','qps','conversion_ms','elapsed_job_s'):
                r[k]=float(r[k])
            r['session']=session
            key=(r['case_id'],r['method'],r['threads_requested'],r['seed'])
            keys.append(key); rows.append(r)
        if len(keys)!=len(set(keys)): raise SystemExit(f'STOP: duplicate job rows in session {session}.')
        keys_by_session.append(set(keys))
    if not all(s==keys_by_session[0] for s in keys_by_session[1:]):
        raise SystemExit('STOP: the three sessions do not have the same case/method/thread/seed jobs.')
    lookup={(r['session'],r['seed'],r['case_id'],r['method'],r['threads_requested']):r for r in rows}
    cases={c['id']:c for c in CFG['parent_part1_cases']}
    groups={}
    for r in rows: groups.setdefault((r['case_id'],r['method'],r['threads_requested']),[]).append(r)
    out=ROOT/'results'/'analysis'; out.mkdir(parents=True,exist_ok=True)
    fields=['case_id','n','d','q','b','method','threads','median_ms','p25_ms','p75_ms','min_ms','max_ms','qps_median',
            'speedup_vs_row1_median','speedup_vs_method1_median','parallel_efficiency_median','conversion_median_ms','actual_threads_median']
    summary=[]
    for (case,method,threads),rs in sorted(groups.items()):
        times=[r['median_ms'] for r in rs]
        base=[]; within=[]; actual=[]
        for r in rs:
            s,seed=r['session'],r['seed']
            row=lookup[(s,seed,case,'row',1)]
            base.append(row['median_ms']/r['median_ms'])
            if method in CFG['methods'] and threads>1:
                t1=lookup[(s,seed,case,method,1)]
                within.append(t1['median_ms']/r['median_ms'])
            elif method.startswith('omp_'):
                within.append(1.0)
            else:
                within.append(1.0)
            actual.append(r['threads_actual'])
        scale=statistics.median(within)
        c=cases[case]
        summary.append({'case_id':case,'n':c['n'],'d':c['d'],'q':c['q'],'b':c['b'],'method':method,'threads':threads,
          'median_ms':statistics.median(times),'p25_ms':qtile(times,.25),'p75_ms':qtile(times,.75),'min_ms':min(times),'max_ms':max(times),
          'qps_median':statistics.median([r['qps'] for r in rs]),'speedup_vs_row1_median':statistics.median(base),
          'speedup_vs_method1_median':scale,'parallel_efficiency_median':scale/threads if method.startswith('omp_') else '',
          'conversion_median_ms':statistics.median([r['conversion_ms'] for r in rs]),'actual_threads_median':statistics.median(actual)})
    with (out/'performance_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
    # Emit an all-case comparison table at a fixed thread count and two scaling plots.
    report=ROOT/'report'; figures=report/'figures'; figures.mkdir(parents=True,exist_ok=True)
    lookup_summary={(r['case_id'],r['method'],r['threads']):r for r in summary}
    table=[r'\begin{table*}[t]',
      r'\caption{Median search time and speedups across three sessions and two seeds. Times are milliseconds per batch. Speedups are relative to one-thread row search; dimension-tile construction is shown separately.}',
      r'\label{tab:part2results}',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',
      r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{rrrrrrrrrrr}',r'\toprule',
      r'$N$ & $d$ & $Q$ & $B$ & Row ms & Query OMP $\times$10 & DB OMP $\times$10 & SIMD tile & Query+SIMD $\times$10 & DB+SIMD $\times$10 & Tile build ms\\',
      r'\midrule']
    def fmt(x): return f'{x:.2f}'
    for case_id,c in sorted(cases.items(),key=lambda kv:(kv[1]['n'],kv[1]['d'],kv[1]['q'],kv[1]['b'])):
        row=lookup_summary[(case_id,'row',1)]
        vals=[lookup_summary[(case_id,m,t)]['speedup_vs_row1_median'] for m,t in [
              ('omp_query',10),('omp_database',10),('simd_tile',1),('omp_query_simd',10),('omp_database_simd',10)]]
        table.append(f"{c['n']} & {c['d']} & {c['q']} & {c['b']} & {fmt(row['median_ms'])} & "
                     + ' & '.join(fmt(v) for v in vals) + ' & '
                     + fmt(lookup_summary[(case_id,'dim_tile',1)]['conversion_median_ms']) + r'\\')
    table += [r'\bottomrule',r'\end{tabular}',r'}',r'\end{table*}']
    (report/'results_table.tex').write_text('\n'.join(table)+'\n')

    def write_scaling(case_id,filename):
        # T=1 rows are not a curve; draw the OpenMP methods over all configured thread counts.
        thread_values=[1,2,4,6,8,10]
        plots=[('omp_query','Query parallel'),('omp_database','Database parallel'),
               ('omp_query_simd','Query + SIMD'),('omp_database_simd','Database + SIMD')]
        tex=[r'\begin{tikzpicture}',r'\begin{axis}[width=\columnwidth,height=5cm,xlabel={Threads},ylabel={Speedup over scalar row},',
             r'xmin=1,xmax=10,ymin=0,grid=major,legend style={font=\scriptsize,at={(0.5,-0.25)},anchor=north,legend columns=2}]']
        # Row is the reference value 1.0 for every thread count.
        tex.append(r'\addplot[dashed,black] coordinates {(1,1) (10,1)};')
        tex.append(r'\addlegendentry{Row reference}')
        for method,label in plots:
            coords=[]
            for t in thread_values:
                r=lookup_summary.get((case_id,method,t))
                if r is not None: coords.append(f"({t},{r['speedup_vs_row1_median']:.6g})")
            if coords:
                tex.append(r'\addplot+[mark=*] coordinates {'+' '.join(coords)+r'};')
                tex.append(r'\addlegendentry{'+label+'}')
        tex += [r'\end{axis}',r'\end{tikzpicture}']
        (figures/filename).write_text('\n'.join(tex)+'\n')
    write_scaling('n16384_d384_q1_b64','scaling_q1.tex')
    write_scaling('n16384_d384_q32_b64','scaling_q32.tex')
    overall={}
    for method in CFG['methods']:
      for threads in CFG['methods'][method]:
        rs=[r for r in summary if r['method']==method and r['threads']==threads]
        overall[f'{method}_t{threads}']={'cases':len(rs),
          'median_speedup_vs_row1_across_cases':statistics.median([r['speedup_vs_row1_median'] for r in rs]) if rs else None,
          'median_speedup_vs_method1_across_cases':statistics.median([r['speedup_vs_method1_median'] for r in rs]) if rs else None,
          'median_efficiency_across_cases':statistics.median([r['parallel_efficiency_median'] for r in rs if r['parallel_efficiency_median']!='']) if any(r['parallel_efficiency_median']!='' for r in rs) else None}
    statuses=[r['status'] for r in rows]
    result={'status':'PASS','sessions':args.sessions,'cases':len(cases),'jobs_per_session':len(keys_by_session[0]),
      'total_jobs':len(rows),'seeds_per_case':len(CFG['seeds']),'runs_per_job':CFG['timing_reps_per_job'],
      'all_jobs_passed_exact_top10':all(s=='PASS' for s in statuses),
      'spread_note':'Quartiles summarize six session-seed median times. They describe these runs and are not confidence intervals.',
      'speedup_note':'Speedup_vs_row1 compares with the serial row baseline using paired session and seed. Speedup_vs_method1 compares each OpenMP method with its own one-thread result.',
      'overall':overall,'source_sha256':metas[0]['source_sha256'],'config_sha256':metas[0]['config_sha256']}
    (out/'analysis_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('overall',)},indent=2))
    print(f"Saved {out/'performance_summary.csv'} and {out/'analysis_summary.json'}")

if __name__=='__main__': main()
