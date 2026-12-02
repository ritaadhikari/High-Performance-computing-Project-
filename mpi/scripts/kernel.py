import ctypes as C
from pathlib import Path
import numpy as np
FP=C.POINTER(C.c_float); UP=C.POINTER(C.c_uint64)
def fp(a): return a.ctypes.data_as(FP)
def up(a): return a.ctypes.data_as(UP)
class Kernel:
 def __init__(self,x,qs,b,k,t,method,build='simd'):
  self.lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'build'/f'libhoc_{build}.so'))
  l=self.lib;l.hoc_create.argtypes=[C.c_size_t]*5+[C.c_int,C.c_char_p,FP,FP];l.hoc_create.restype=C.c_void_p
  l.hoc_generate.argtypes=[FP,C.c_size_t,C.c_size_t,C.c_uint64,C.c_int,C.c_int]
  l.hoc_queries.argtypes=[C.c_void_p,FP];l.hoc_run.argtypes=[C.c_void_p]
  l.hoc_answers.argtypes=[C.c_void_p,FP,UP,C.c_size_t,C.c_uint64]
  l.hoc_conversion.argtypes=[C.c_void_p];l.hoc_conversion.restype=C.c_double
  l.hoc_threads.argtypes=[C.c_void_p];l.hoc_threads.restype=C.c_int
  l.hoc_destroy.argtypes=[C.c_void_p]
  self.ptr=l.hoc_create(len(x),x.shape[1],len(qs),b,k,t,method.encode(),fp(x),fp(qs))
  if not self.ptr:raise RuntimeError('C++ kernel construction failed')
  self.k=k;self.scores=np.empty((len(qs),k),dtype=np.float32);self.ids=np.empty((len(qs),k),dtype=np.uint64)
 def query(self,qs):self.lib.hoc_queries(self.ptr,fp(qs))
 def run(self):self.lib.hoc_run(self.ptr)
 def answers(self,offset=0):
  self.lib.hoc_answers(self.ptr,fp(self.scores),up(self.ids),self.k,offset);return self.scores,self.ids
 def generate(self,out,seed,fixture='random',is_query=False):self.lib.hoc_generate(fp(out),len(out),out.shape[1],seed,{'random':0,'ties':1,'signed':2}[fixture],is_query)
 def close(self):
  if self.ptr:self.lib.hoc_destroy(self.ptr);self.ptr=None
