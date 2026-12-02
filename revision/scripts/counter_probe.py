#!/usr/bin/env python3
"""Read-only counter availability probe. No sudo or permission changes."""
import ctypes as C,os,platform,json,errno,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];out=root/'results/counter_probe.json'
record={'platform':platform.platform(),'measurements':{},'measured_cache_misses':False}
if platform.system()=='Linux':
 class Attr(C.Structure):_fields_=[('type',C.c_uint32),('size',C.c_uint32),('config',C.c_uint64),('sample_period',C.c_uint64),('sample_type',C.c_uint64),('read_format',C.c_uint64),('flags',C.c_uint64),('rest',C.c_ubyte*64)]
 syscall={'x86_64':298,'aarch64':241}.get(platform.machine());lib=C.CDLL(None,use_errno=True)
 for name,event in [('cpu_cycles',0),('instructions',1),('cache_references',2),('cache_misses',3)]:
  a=Attr();a.type=0;a.size=C.sizeof(a);a.config=event;a.flags=(1<<5)|(1<<6)
  fd=lib.syscall(syscall,C.byref(a),0,-1,-1,0) if syscall else -1
  if fd<0:record['measurements'][name]={'available':False,'error':os.strerror(C.get_errno()) if syscall else 'unsupported architecture'}
  else:os.close(fd);record['measurements'][name]={'available':True,'note':'Available probe only; no search-region count collected.'}
else:record['measurements']['status']='No macOS counter collection implemented; no Instruments invocation or Xcode requirement.'
try:
 r=subprocess.run(['objdump','-d',str(root/'build/librevision.so')],capture_output=True,text=True,check=True)
 lines=[x for x in r.stdout.splitlines() if any(word in x for word in ['mulps','addps','subps','vmulps','vaddps'])]
 (root/'results/vector_instructions.txt').write_text('\n'.join(lines)+'\n');record['packed_instruction_lines']=len(lines);record['instruction_note']='Static binary evidence only; not SIMD utilization or dynamic instruction counts.'
except (OSError,subprocess.CalledProcessError):record['instruction_note']='Disassembler unavailable; inspect binary separately.'
out.write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
