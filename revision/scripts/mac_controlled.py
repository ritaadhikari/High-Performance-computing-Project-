#!/usr/bin/env python3
"""Rerun original M4 experiments with an AC guard. Python standard library only."""
import argparse,os,platform,subprocess,shutil,json,time,sys,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];WORK=ROOT/'mac_controlled_part2'
def read(*cmd):
 try:return subprocess.check_output(cmd,stderr=subprocess.STDOUT,text=True,timeout=5).strip()
 except (OSError,subprocess.SubprocessError) as e:return 'UNAVAILABLE: '+str(e)
def snap():return {'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'battery':read('pmset','-g','batt'),'settings':read('pmset','-g','custom'),'thermal':read('pmset','-g','therm'),'load':os.getloadavg()}
def guard(s,settings):
 if "AC Power" not in s['battery']:raise RuntimeError('STOP: Mac must stay connected to AC power. This session is not valid.')
 if s['settings']!=settings:raise RuntimeError('STOP: power settings changed during the experiment.')
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--session',type=int,choices=[1,2,3]);p.add_argument('--finish',action='store_true');a=p.parse_args()
 if platform.system()!='Darwin':raise SystemExit('This runner is for your Mac. Do not label Linux results as Mac results.')
 prefix=os.environ.get('CONDA_PREFIX')
 if not prefix:raise SystemExit('Activate hoc-openmp first.')
 env=os.environ.copy();env['SDKROOT']='/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk'
 env['CXX']=env.get('CXX',prefix+'/bin/arm64-apple-darwin20.0.0-clang++');make=Path(prefix)/'bin/make'
 if a.prepare:
  if WORK.exists():raise SystemExit(f'{WORK.name} already exists. It was kept; do not overwrite completed sessions.')
  shutil.copytree(ROOT/'experiment_mac',WORK,ignore=shutil.ignore_patterns('build','results','__pycache__','report','.DS_Store'))
  subprocess.run([str(make),'all','test'],cwd=WORK,env=env,check=True)
  print('Ready. Keep the Mac plugged in, use the same power mode, close heavy apps, and let it idle before each session.')
 if a.session:
  if not WORK.exists():raise SystemExit('Run --prepare first.')
  print('Keep AC connected. Use the same power mode and room conditions. Close heavy apps. Let the Mac idle for 10 minutes before this session.')
  if input('After those steps, type READY and press Enter: ').strip()!='READY':raise SystemExit('No session started.')
  first=snap();guard(first,first['settings'])
  controls=WORK/'controls';controls.mkdir(exist_ok=True);settings=controls/'power_settings.txt'
  if settings.exists() and settings.read_text()!=first['settings']:raise SystemExit('Power settings differ from the earlier controlled session. Restore the same setting before running.')
  settings.write_text(first['settings']);log=controls/f'session_{a.session:02d}.json'
  if log.exists():raise SystemExit('This session control log already exists; it was kept.')
  rec={'status':'RUNNING','session':a.session,'snapshots':[first],'idle_protocol':'User confirmed READY after requested 10-minute idle; no temperature sensor assumed.'};log.write_text(json.dumps(rec,indent=2))
  process=subprocess.Popen([sys.executable,'scripts/run_experiment.py','--session',str(a.session)],cwd=WORK,env=env)
  try:
   while process.poll() is None:
    try:process.wait(timeout=10)
    except subprocess.TimeoutExpired:pass
    s=snap();rec['snapshots'].append(s);guard(s,first['settings']);log.write_text(json.dumps(rec,indent=2))
   if process.returncode:raise RuntimeError('Benchmark failed; inspect the terminal output.')
   rec['status']='PASS'
  except Exception as e:
   process.terminate();process.wait();rec['status']='INVALID';rec['reason']=str(e);raise
  finally:log.write_text(json.dumps(rec,indent=2))
  print('Session complete. Let the Mac idle before the next session.')
 if a.finish:
  for n in [1,2,3]:
   r=json.loads((WORK/'controls'/f'session_{n:02d}.json').read_text())
   if r['status']!='PASS':raise SystemExit('A controlled session is missing or invalid.')
  subprocess.run([sys.executable,'scripts/analyze_results.py'],cwd=WORK,env=env,check=True)
  dest=ROOT/'Mac_Controlled_Results_Return.zip'
  with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
   for folder in ['results','controls','build','config','src']:
    for f in (WORK/folder).rglob('*'):
     if f.is_file() and (folder!='build' or f.suffix in ['.txt','.json']):z.write(f,str(Path('mac_controlled_part2')/f.relative_to(WORK)))
   z.write(WORK/'Makefile','mac_controlled_part2/Makefile')
  print('UPLOAD THIS FILE:',dest)
if __name__=='__main__':main()
