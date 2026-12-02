#!/usr/bin/env python3
"""Run one repeatable Part 2 benchmark session and save every job summary."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import pathlib
import platform
import random
import subprocess
import sys
import time

ROOT=pathlib.Path(__file__).resolve().parents[1]
CONFIG=ROOT/'config'/'experiment.json'
SCALAR=ROOT/'build'/'parallel_search_scalar'
SIMD=ROOT/'build'/'parallel_search_simd'
FIELDS=['session','case_id','method','n','d','q','k','b','seed','threads_requested','threads_actual',
        'reps','loops_per_window','median_ms','p25_ms','p75_ms','min_ms','max_ms','qps',
        'conversion_ms','simd_build','fixture','status','started_utc','elapsed_job_s']

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def power_snapshot():
    try:
        p=subprocess.run(['pmset','-g','batt'],capture_output=True,text=True,timeout=3)
        if p.returncode==0: return p.stdout.strip()
    except (OSError,subprocess.TimeoutExpired): pass
    return 'Not available on this operating system'

def hardware_model():
    try:
        p=subprocess.run(['sysctl','-n','machdep.cpu.brand_string'],capture_output=True,text=True,timeout=3)
        if p.returncode==0: return p.stdout.strip()
    except (OSError,subprocess.TimeoutExpired): pass
    return platform.processor() or 'Not reported by operating system'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session',type=int,choices=(1,2,3),help='full session number; use one new session folder per run')
    ap.add_argument('--quick',action='store_true',help='short setup/correctness check; do not include these numbers in final results')
    args=ap.parse_args()
    if not args.quick and args.session is None: ap.error('provide --session 1, 2, or 3, or use --quick')
    if not SCALAR.is_file() or not SIMD.is_file():
        raise SystemExit('STOP: run `make all` from the package folder first.')
    cfg=json.loads(CONFIG.read_text())
    if args.quick:
        cases=[cfg['parent_part1_cases'][i] for i in cfg['quick_cases']]
        seeds=cfg['quick_seeds']; reps=cfg['quick_reps']; min_ms=cfg['quick_minimum_window_ms']
        thread_map={m:sorted(set(ts).intersection(cfg['quick_threads'])) for m,ts in cfg['methods'].items()}
        tag='quick_check'
    else:
        cases=cfg['parent_part1_cases']; seeds=cfg['seeds']; reps=cfg['timing_reps_per_job']
        min_ms=cfg['minimum_timing_window_ms']; thread_map=cfg['methods']; tag=f"session_{args.session:02d}"
    out=ROOT/'results'/tag
    if out.exists(): raise SystemExit(f'STOP: {out} already exists. Keep it, or choose a clean copy of the package.')
    out.mkdir(parents=True)
    jobs=[(case,method,threads,seed) for case in cases for method,thread_values in thread_map.items() for threads in thread_values for seed in seeds]
    random.Random(2026+(args.session or 0)).shuffle(jobs)
    meta={
      'status':'RUNNING','session':args.session if not args.quick else 'quick_check','quick_check':args.quick,
      'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'platform':platform.platform(),
      'processor':hardware_model(),'logical_cpu_count':os.cpu_count(),'power_snapshot_at_start':power_snapshot(),
      'compiler':(ROOT/'build'/'compiler.txt').read_text().strip() if (ROOT/'build'/'compiler.txt').exists() else 'see build output',
      'source_sha256':hashlib.sha256((ROOT/'src'/'parallel_search.cpp').read_bytes()+(ROOT/'Makefile').read_bytes()).hexdigest(),'config_sha256':sha256(CONFIG),
      'cases':len(cases),'jobs_expected':len(jobs),'seeds':seeds,'timing_reps_per_job':reps,
      'minimum_window_ms':min_ms,'thread_map':thread_map,
      'power_source_note':'For the full three-session result, keep power source and other conditions the same in all sessions. Connect the Mac to power and close heavy background work.'
    }
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    env=os.environ.copy();env['OMP_DYNAMIC']='FALSE';env['OMP_MAX_ACTIVE_LEVELS']='1'
    raw_path=out/'raw.csv'
    with raw_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
        started_all=time.monotonic()
        for index,(case,method,threads,seed) in enumerate(jobs,1):
            binary=SIMD if method.endswith('_simd') or method=='simd_tile' else SCALAR
            cmd=[str(binary),'--method',method,'--n',str(case['n']),'--d',str(case['d']),
                 '--q',str(case['q']),'--b',str(case['b']),'--k',str(case['k']),
                 '--seed',str(seed),'--threads',str(threads),'--reps',str(reps),
                 '--min-ms',str(min_ms),'--fixture','random']
            started=dt.datetime.now(dt.timezone.utc).isoformat();t0=time.monotonic()
            try:
                result=subprocess.run(cmd,capture_output=True,text=True,env=env,check=True)
                obj=json.loads(result.stdout)
                if obj.get('status')!='PASS': raise RuntimeError('the executable did not report PASS')
                row={**obj,'session':meta['session'],'case_id':case['id'],'k':case['k'],
                     'fixture':'random','status':'PASS','started_utc':started,'elapsed_job_s':time.monotonic()-t0}
                writer.writerow({k:row.get(k,'') for k in FIELDS});f.flush()
            except Exception as e:
                err={'session':meta['session'],'case_id':case['id'],'method':method,'threads':threads,'seed':seed,'error':str(e)}
                (out/'FAILED.json').write_text(json.dumps(err,indent=2)+'\n')
                meta['status']='FAILED';meta['failed_job']=err
                (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
                raise SystemExit(f"STOP: job {index}/{len(jobs)} failed; details saved in {out/'FAILED.json'}")
            if index==1 or index%25==0 or index==len(jobs):
                print(f"{index}/{len(jobs)} jobs complete; elapsed {time.monotonic()-started_all:.1f} s",flush=True)
    meta['status']='PASS';meta['finished_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    meta['elapsed_total_s']=time.monotonic()-started_all
    meta['raw_sha256']=sha256(raw_path)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'status':'PASS','results':str(out),'jobs':len(jobs),'seconds':round(meta['elapsed_total_s'],1)},indent=2))

if __name__=='__main__': main()
