# SPDX-License-Identifier: MIT
import array, csv, io, json, math, os, struct, subprocess, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import ctypes as C
import capture, observe, replay, run

class Fixture:
    def __init__(self):
        self.keep={};self.names={}
    def tensor(self,shape,values,fmt="f",name="",src=(),pad=0):
        t=observe.TensorPrefix();t.type=0 if fmt=="f" else 1;t.ne[:]=shape
        sz=struct.calcsize("<"+fmt);t.nb[:]=[sz,shape[0]*sz+pad,(shape[0]*sz+pad)*shape[1],(shape[0]*sz+pad)*shape[1]*shape[2]]
        size=sum((n-1)*b for n,b in zip(shape,t.nb))+sz
        buf=C.create_string_buffer(size);i=0
        for z in range(shape[2]):
            for y in range(shape[1]):
                for x in range(shape[0]):
                    struct.pack_into("<"+fmt,buf,x*t.nb[0]+y*t.nb[1]+z*t.nb[2],values[i]);i+=1
        for i,ptr in enumerate(src):t.src[i]=ptr
        ptr=C.addressof(t);self.keep[ptr]=(t,buf);self.names[ptr]=name.encode()
        return ptr
    def ggml_nbytes(self,p):return len(self.keep[p][1])
    def ggml_backend_tensor_get(self,p,dst,off,size):C.memmove(dst,C.addressof(self.keep[p][1])+off,size)
    def ggml_get_name(self,p):return self.names[p]
    def row(self,p,h):return observe.API.row(self,p,h)
    def make(self,dir,broken=False):
        n,d,dv,hq,hk=8,32,8,32,2;ids=list(range(6))
        k=self.tensor((d,n,hk,1),[float(j+g) if i==0 else 0. for g in range(hk) for j in range(n) for i in range(d)],"e",pad=8)
        q=self.tensor((d,1,hq,1),[1. if i==0 else 0. for h in range(hq) for i in range(d)])
        kq=self.tensor((n,1,hq,1),[0.]*(n*hq),name="kq-0",src=(k,q))
        scale=1/math.sqrt(d)
        p=[];output=[]
        for h in range(hq):
            g=h//16;z=[math.exp((j+g)*scale) for j in ids];total=sum(z);w=[a/total for a in z];p+=w+[0.]*(n-len(ids))
            output +=[sum(w[j]*(j+g+v) for j in ids) for v in range(dv)]
        soft=self.tensor((n,1,hq,1),p,name="kq_soft_max-0",src=(kq,))
        struct.pack_into("<ff",self.keep[soft][0].op_params,0,scale,0.)
        v=self.tensor((n,dv,hk,1),[float(j+g+i) for g in range(hk) for i in range(dv) for j in range(n)],"e",pad=6)
        o=self.tensor((dv,1,hq,1),output,name="kqv-0",src=(v,soft))
        if broken:self.names[soft]=b"unknown"
        c=capture.ReplayCapture(self,observe.TensorPrefix,dir)
        c.event("kq",0,kq);c.event("kq_soft_max",0,soft,ids,len(ids));c.event("kqv",0,o)
        return c
class CaptureTests(unittest.TestCase):
    def test_strides_and_replay_format(self):
        with tempfile.TemporaryDirectory() as d:
            c=Fixture().make(d)
            self.assertEqual(c.completed,[0]);self.assertFalse(c.errors)
            p=Path(d)/"local_replay/layer-00.hkv";blob=p.read_bytes()
            self.assertEqual(struct.unpack_from("<8s7I",blob),(capture.MAGIC,0,6,32,8,32,2,1))
            start=40+32*32*4
            self.assertEqual(struct.unpack_from("<32f",blob,start),(0.,)*32)
            self.assertEqual(struct.unpack_from("<f",blob,start+6*32*4)[0],1.)
            vstart=start+2*6*32*4
            self.assertEqual(struct.unpack_from("<8f",blob,vstart+8*4),tuple(float(1+i) for i in range(8)))
            self.assertEqual(len(blob),40+4*(32*32+2*6*32+2*6*8+32*6+32*8))
            exe=Path(__file__).resolve().parent/"bench-linux-x64"
            if os.name=="posix" and exe.exists():
                result=subprocess.run([str(exe),str(p)],capture_output=True,text=True,check=True)
                rows=list(csv.DictReader(io.StringIO(result.stdout)))
                self.assertEqual(len(rows),32)
                self.assertTrue(all(r["reference_ok"]=="1" and r["guard_ok"]=="1" for r in rows))
    def test_wrong_operation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            c=Fixture().make(d,True);self.assertTrue(c.errors);self.assertFalse(c.completed)
            self.assertFalse(list((Path(d)/"local_replay").glob("*.hkv")))
    def test_capture_not_shared(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);c=Fixture().make(d)
            z=run.zip_result(d,"COMPLETE",5*run.GIB,0,0,"","replay")
            import zipfile
            with zipfile.ZipFile(z) as f:self.assertNotIn("local_replay/layer-00.hkv",f.namelist())
    def test_replay_status_requires_complete(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);(d/"observation.json").write_text(json.dumps({"status":"INCOMPLETE"}))
            with self.assertRaises(ValueError):replay.run(d,lambda:(6*run.GIB,32*run.GIB),run.FLOOR)
if __name__=="__main__":unittest.main(verbosity=2)
