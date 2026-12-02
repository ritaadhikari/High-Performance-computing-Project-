import ctypes as C
from pathlib import Path
import numpy as np
FP=C.POINTER(C.c_float);UP=C.POINTER(C.c_uint64);DP=C.POINTER(C.c_double)
def fp(a):return a.ctypes.data_as(FP)
def up(a):return a.ctypes.data_as(UP)
LIB=C.CDLL(str(Path(__file__).resolve().parents[1]/'build/librevision.so'))
LIB.rv_create.argtypes=[C.c_size_t]*5+[C.c_int]*5+[FP,FP];LIB.rv_create.restype=C.c_void_p
LIB.rv_run.argtypes=[C.c_void_p];LIB.rv_query.argtypes=[C.c_void_p,FP]
LIB.rv_phases.argtypes=[C.c_void_p,DP];LIB.rv_layout.argtypes=[C.c_void_p];LIB.rv_layout.restype=C.c_double
LIB.rv_threads.argtypes=[C.c_void_p];LIB.rv_threads.restype=C.c_int
LIB.rv_answers.argtypes=[C.c_void_p,FP,UP,C.c_size_t,C.c_uint64];LIB.rv_destroy.argtypes=[C.c_void_p]
LIB.rv_generate.argtypes=[FP,C.c_size_t,C.c_size_t,C.c_uint64,C.c_int,C.c_int]
def generate(n,d,seed,fixture=0,query=False):
 a=np.empty((n,d),dtype='float32');LIB.rv_generate(fp(a),n,d,seed,fixture,query);return a
class Kernel:
 def __init__(self,x,y,c,b=64,metric='ip'):
  self.p=LIB.rv_create(len(x),x.shape[1],len(y),b,10,c['t'],c['layout']=='tile',c['simd'],c['division']=='database',metric=='l2',fp(x),fp(y))
  if not self.p:raise RuntimeError('Kernel construction failed')
  self.s=np.empty((len(y),10),'float32');self.i=np.empty((len(y),10),'uint64');self.ph=np.zeros(4,'float64')
 def query(self,y):LIB.rv_query(self.p,fp(y))
 def run(self):LIB.rv_run(self.p)
 def phase(self):LIB.rv_phases(self.p,self.ph.ctypes.data_as(DP));return self.ph.copy()
 def answer(self,offset=0):LIB.rv_answers(self.p,fp(self.s),up(self.i),10,offset);return self.s.copy(),self.i.copy()
 def layout(self):return LIB.rv_layout(self.p)
 def actual_threads(self):return LIB.rv_threads(self.p)
 def close(self):
  if self.p:LIB.rv_destroy(self.p);self.p=None
