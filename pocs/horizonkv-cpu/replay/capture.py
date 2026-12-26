# SPDX-License-Identifier: MIT
"""Bounded, local-only Q/K/V capture for pinned b13604 graph, single final query."""
import array, ctypes as C, math, os, struct
from pathlib import Path

LAYERS = (0, 1, 3, 24, 25, 51)
MAX_BYTES = 32 * 1024**2
MAGIC = b'HKV030\x00\x00'

def pack_floats(values):
    a = array.array("f", values)
    if any(not math.isfinite(x) for x in a):
        raise ValueError("non-finite captured tensor")
    if struct.pack("=I",1) != struct.pack("<I",1): a.byteswap()
    return a.tobytes()

class Tensor:
    def __init__(self, api, ptr, prefix):
        if not ptr: raise ValueError("missing tensor")
        t=C.cast(ptr,C.POINTER(prefix)).contents
        self.ne=tuple(t.ne); self.nb=tuple(t.nb); self.src=tuple(t.src)
        self.params=bytes(t.op_params)
        if t.type not in (0,1) or self.ne[3]!=1 or any(v<1 for v in self.ne):
            raise ValueError(f"unsupported QKV dtype/shape {t.type} {self.ne}")
        self.sz=4 if t.type==0 else 2; self.fmt="f" if t.type==0 else "e"
        self.size=api.ggml_nbytes(ptr)
        required=sum((n-1)*s for n,s in zip(self.ne,self.nb))+self.sz
        if not 0<required<=self.size<=MAX_BYTES or any(x<self.sz for x in self.nb):
            raise ValueError("unsupported span/stride")
        self.buf=C.create_string_buffer(self.size)
        api.ggml_backend_tensor_get(ptr,self.buf,0,self.size)
    def row(self,j,k):
        if not (0<=j<self.ne[1] and 0<=k<self.ne[2]): raise ValueError("row out of range")
        off=j*self.nb[1]+k*self.nb[2]
        if self.nb[0]==self.sz:
            return struct.unpack_from("<"+self.fmt*self.ne[0],self.buf,off)
        return tuple(struct.unpack_from("<"+self.fmt,self.buf,off+i*self.nb[0])[0] for i in range(self.ne[0]))

def prefix_at(ptr,prefix):
    if not ptr: raise ValueError("null op tensor")
    return C.cast(ptr,C.POINTER(prefix)).contents

class ReplayCapture:
    """Only 6 layers. Write each after complete graph operands and reference output.
    No raw tensors in share ZIP; snapshots contain synthetic prompt activations.
    """
    def __init__(self,api,prefix,out):
        self.api=api; self.prefix=prefix; self.out=Path(out)/"local_replay"
        self.out.mkdir(exist_ok=False)
        self.pending={}; self.completed=[]; self.errors=[]
    def want(self,kind,layer):
        return layer in LAYERS and kind in ("kq","kq_soft_max","kqv")
    def event(self,kind,layer,ptr,valid=None,history=None):
        if not self.want(kind,layer):return
        p=self.prefix
        try:
            if kind=="kq":
                if self.pending or layer in self.completed:raise ValueError("unexpected capture order")
                t=prefix_at(ptr,p)
                if t.src[2] or t.src[3]: raise ValueError("scaled matmul not supported")
                k=Tensor(self.api,t.src[0],p);q=Tensor(self.api,t.src[1],p)
                d,n,hk,_=k.ne;dq,one,hq,_=q.ne
                if dq!=d or one!=1 or hq!=32 or hk!=2 or not 1<=n<=8192 or not 1<=d<=512 or d%32:
                    raise ValueError(f"unexpected K/Q shape {k.ne}/{q.ne}")
                if tuple(t.ne)!=(n,1,hq,1):raise ValueError("unexpected KQ output shape")
                self.pending[layer]=(k,q)
            elif kind=="kq_soft_max":
                k,q=self.pending[layer]; d,n,hk,_=k.ne; hq=q.ne[2]
                t=prefix_at(ptr,p); scale,bias=struct.unpack_from("<ff",bytes(t.op_params))
                if not math.isfinite(scale) or scale<=0 or abs(scale-1/math.sqrt(d))>1e-6 or bias!=0 or t.src[2]:
                    raise ValueError("unsupported attention scaling/bias")
                if not valid or tuple(t.ne)!=(n,1,hq,1):raise ValueError("mask/score mismatch")
                if self.api.ggml_get_name(t.src[0])!=f"kq-{layer}".encode():
                    raise ValueError("unrecognized pre-softmax transformation")
                ordered=valid==list(range(history))
                if len(valid)>4096:raise ValueError("replay cap exceeded")
                probs=pack_floats(row[i] for row in (self.api.row(ptr,h) for h in range(hq)) for i in valid)
                kb=pack_floats(x for g in range(hk) for i in valid for x in k.row(i,g))
                qb=pack_floats(x for h in range(hq) for x in q.row(0,h))
                # Drop source buffers before V is copied.
                self.pending[layer]=(d,n,hq,hk,tuple(valid),ordered,scale,kb,qb,probs)
            else:
                d,n,hq,hk,ids,ordered,scale,kb,qb,probs=self.pending.pop(layer)
                t=prefix_at(ptr,p)
                if t.src[2] or t.src[3]:raise ValueError("scaled value matmul not supported")
                if self.api.ggml_get_name(t.src[1])!=f"kq_soft_max-{layer}".encode():
                    raise ValueError("unrecognized attention weights")
                v=Tensor(self.api,t.src[0],p);o=Tensor(self.api,ptr,p)
                nv,dv,hkv,_=v.ne
                if nv!=n or hkv!=hk or not 1<=dv<=512 or o.ne!=(dv,1,hq,1):
                    raise ValueError(f"unexpected V/output shape {v.ne}/{o.ne}")
                # V [key,dv,kvhead,1] -> [kvhead,valid_key,dv]
                vb=array.array("f")
                for g in range(hk):
                    cols=[v.row(j,g) for j in range(dv)]
                    vb.extend(cols[j][i] for i in ids for j in range(dv))
                if any(not math.isfinite(x) for x in vb):raise ValueError("nonfinite V")
                if struct.pack("=I",1)!=struct.pack("<I",1):vb.byteswap()
                ob=pack_floats(x for h in range(hq) for x in o.row(0,h))
                path=self.out/f"layer-{layer:02d}.hkv";tmp=path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    f.write(struct.pack("<8s7If",MAGIC,layer,len(ids),d,dv,hq,hk,int(ordered),scale))
                    for b in (qb,kb,vb.tobytes(),probs,ob):f.write(b)
                os.replace(tmp,path)
                self.completed.append(layer)
        except Exception as e:
            self.pending.clear()
            self.errors.append(f"layer {layer} {kind}: {type(e).__name__}: {e}")
    def summary(self):
        return dict(selected_layers=list(LAYERS),completed_layers=self.completed,errors=self.errors,
                    complete=sorted(self.completed)==list(LAYERS) and not self.errors and not self.pending,
                    raw_local_only=True)
