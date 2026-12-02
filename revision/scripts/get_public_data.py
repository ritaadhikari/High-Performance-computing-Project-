#!/usr/bin/env python3
"""Fetch a fixed SIFT1M prefix; store its hashes and exact source, not invented embeddings."""
from pathlib import Path
import urllib.request,hashlib,json,numpy as np
root=Path(__file__).resolve().parents[1];dest=root/'data';dest.mkdir(exist_ok=True)
commit='0bc1ed67fc2626bc6f110c8794a70572681b7395'
base=f'https://huggingface.co/datasets/hhy3/ann-datasets/resolve/{commit}/sift1M/'
meta={'name':'SIFT1M prefix','dimension':128,'metric':'squared L2','preprocessing':'No normalization; first 65536 base vectors and first 256 queries, unchanged float32 descriptors.','original_source':'http://corpus-texmex.irisa.fr/','mirror_commit':commit,'files':{}}
arrays={}
for kind,rows in [('base',65536),('query',256)]:
 url=base+f'sift_{kind}.fvecs';size=rows*129*4
 req=urllib.request.Request(url,headers={'Range':f'bytes=0-{size-1}'})
 with urllib.request.urlopen(req,timeout=60) as f:
  raw=f.read(size)
 if len(raw)!=size:raise RuntimeError(f'Incomplete {kind}: {len(raw)} != {size}')
 ints=np.frombuffer(raw,dtype='<i4').reshape(rows,129)
 if not np.all(ints[:,0]==128):raise RuntimeError('Wrong fvecs dimensions')
 a=ints[:,1:].copy().view('<f4')
 if not np.isfinite(a).all():raise RuntimeError('Nonfinite descriptor')
 arrays[kind]=a;meta['files'][kind]={'url':url,'rows':rows,'prefix_bytes':size,'prefix_sha256':hashlib.sha256(raw).hexdigest()}
 print(kind,a.shape,flush=True)
np.savez_compressed(dest/'sift_prefix.npz',**arrays)
meta['archive_sha256']=hashlib.sha256((dest/'sift_prefix.npz').read_bytes()).hexdigest()
(dest/'sift_metadata.json').write_text(json.dumps(meta,indent=2));print('Saved',dest/'sift_prefix.npz')
