#!/usr/bin/env python3
import os,sys,subprocess,platform,json,hashlib,shlex
from pathlib import Path
root=Path(__file__).resolve().parents[1]; (root/'build').mkdir(exist_ok=True)
mac=platform.system()=='Darwin'
cxx=os.environ.get('CXX','g++' if not mac else 'clang++')
version=subprocess.check_output([cxx,'--version'],text=True)
flags=['-std=c++17','-O3','-Wall','-Wextra','-Wpedantic','-ffp-contract=off','-fopenmp','-fPIC','-shared']
flags+=['-fno-vectorize','-fno-slp-vectorize'] if 'clang' in version.lower() else ['-fno-tree-vectorize','-fno-tree-slp-vectorize']
if mac:
 sdk=os.environ.get('SDKROOT','/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk');prefix=os.environ.get('CONDA_PREFIX')
 if not prefix:raise SystemExit('Activate hoc-openmp first. No Xcode or administrator command is needed.')
 flags+=['-isysroot',sdk,'-I'+prefix+'/include','-L'+prefix+'/lib','-Wl,-rpath,'+prefix+'/lib']
cmd=[cxx,*flags,str(root/'src/kernel.cpp'),'-o',str(root/'build/librevision.so')]
subprocess.run(cmd,check=True)
record={'compiler':version,'command':cmd,'source_sha256':hashlib.sha256((root/'src/kernel.cpp').read_bytes()).hexdigest(),'platform':platform.platform()}
(root/'build/build.json').write_text(json.dumps(record,indent=2));print('Built',root/'build/librevision.so')
