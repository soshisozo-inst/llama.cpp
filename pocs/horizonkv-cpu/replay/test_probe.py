# SPDX-License-Identifier: MIT
"""Offline tests. No model or DLL is required."""
import csv, ctypes as C, io, json, math, tempfile, unittest, zipfile
from unittest.mock import patch
from pathlib import Path
import observe as o
import run

class FakeAPI:
    def __init__(self,mask,heads):
        self.mask=mask
        self.mask_t=o.TensorPrefix()
        self.mask_t.ne[:]=[len(mask),1,1,1];self.mask_t.nb[:]=[4,len(mask)*4,len(mask)*4,len(mask)*4]
        self.t=o.TensorPrefix();self.t.ne[:]=[len(mask),1,len(heads),1]
        self.t.src[1]=C.addressof(self.mask_t)
        self.heads=heads
    def ggml_get_name(self,p):return b"kq_soft_max-0"
    def ggml_op_desc(self,p):return b"SOFT_MAX"
    def row(self,p,h=0):return self.mask if p==C.addressof(self.mask_t) else self.heads[h]

class ProbeTests(unittest.TestCase):
    def test_metrics_and_layout(self):o.self_test()
    def test_callback_and_csv(self):
        n=2000
        mask=[0.0]*n+[float("-inf")]*48
        weights=[1/n]*n+[0.0]*48
        api=FakeAPI(mask,[weights,weights]);f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=o.FIELDS);w.writeheader()
        obs=o.Observer(api,w,f);obs.nlayer=1;obs.nhead=2
        p=C.addressof(api.t)
        self.assertFalse(obs.cb(p,True,None));self.assertTrue(obs.cb(p,False,None))
        obs.arm("fixture",n,0)
        self.assertTrue(obs.cb(p,True,None));self.assertTrue(obs.cb(p,False,None))
        obs.finish()
        self.assertEqual(len(obs.rows),2);self.assertEqual(obs.rows[0]["valid_keys"],n)
        self.assertEqual(obs.rows[0]["key_slots"],2048);self.assertEqual(obs.rows[0]["oracle_status"],"NO_CANDIDATE_AT_SCREEN")
        self.assertEqual(o.report_rows(obs.rows)[0]["head_rows"],2)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(f.getvalue())))),2)
        api.heads[0][-1]=.1
        obs.arm("bad",n,0);obs.cb(p,True,None);obs.cb(p,False,None)
        with self.assertRaises(RuntimeError):obs.finish()
    def test_tensor_stride_reads(self):
        t=o.TensorPrefix();t.type=0;t.ne[:]=[3,1,2,1];t.nb[:]=[4,12,16,32]
        data=(C.c_float*8)(1,2,3,999,4,5,6,999)
        class Reader:
            def ggml_nbytes(self,p):return 28
            def ggml_backend_tensor_get(self,p,dst,offset,size):C.memmove(dst,C.addressof(data)+offset,size)
        p=C.addressof(t)
        self.assertEqual(o.API.row(Reader(),p,0),(1,2,3));self.assertEqual(o.API.row(Reader(),p,1),(4,5,6))
    def test_extract_and_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/"cpu.zip"
            with zipfile.ZipFile(p,"w") as z:
                for name in ("llama.dll","ggml-base.dll","ggml.dll"):z.writestr("bin/"+name,b"fixture")
            out=d/"extract";out.mkdir();self.assertEqual(run.extract_cpu(p,out),out/"bin")
            with zipfile.ZipFile(p,"w") as z:z.writestr("../bad",b"bad")
            with self.assertRaises(ValueError):run.extract_cpu(p,out)
    def test_profiles_and_checkpoint(self):
        self.assertEqual(o.PROFILES["short"][:4],(512,64,32,320))
        self.assertEqual(o.PROFILES["medium"][:4],(2048,64,32,2000))
        self.assertEqual(o.PROFILES["long"][:4],(4096,64,32,4000))
        self.assertFalse(o.PROFILES["short"][-1])
        self.assertTrue(o.PROFILES["parity"][-1])
        self.assertEqual(run.FLOOR,4*run.GIB)
        self.assertLess(run.POLL_SECONDS,.2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"observation.json"
            o.atomic_json(p,{"stage":"MODEL_READY","layers":52})
            o.atomic_json(p,{"stage":"OBS_LAST_QUERY","layers":52})
            self.assertEqual(json.loads(p.read_text()),{"stage":"OBS_LAST_QUERY","layers":52})
            self.assertFalse(p.with_suffix(".json.tmp").exists())
    def test_worker_model_metadata_persisted_before_context_and_fail(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            class FakeModelAPI:
                model_defaults=o.ModelParams();ctx_defaults=o.ContextParams()
                devices=[{"name":"CPU","type":0}]
                def llama_version(self):return b"fixture"
                def ggml_commit(self):return b"fixture"
                def llama_model_load_from_file(self,*args):return 1
                def llama_model_meta_val_str(self,model,key,buf,n):
                    buf.value=b"muse-glimmer";return len(buf.value)
                def llama_model_n_layer(self,m):return 52
                def llama_model_n_head(self,m):return 1
                def llama_model_n_head_kv(self,m):return 1
                def llama_model_n_layer_swa(self,m):return 39
                def llama_model_n_swa(self,m):return 1024
                def llama_model_get_vocab(self,m):return 1
                def llama_vocab_n_tokens(self,v):return 100
                def llama_init_from_model(self,m,cp):
                    checkpoint=json.loads((out/"observation.json").read_text(encoding="utf-8"))
                    assert checkpoint["stage"]=="CONTEXT_INIT" and checkpoint["layers"]==52
                    assert (cp.n_ctx,cp.n_batch,cp.n_ubatch)==(512,64,32)
                    raise RuntimeError("fixture interrupted during context init")
                def llama_model_free(self,m):pass
                def llama_backend_free(self):pass
            with patch.object(o,"API",return_value=FakeModelAPI()):
                with self.assertRaisesRegex(RuntimeError,"fixture interrupted"):
                    o.run_worker(out,out/"fixture.gguf",out,"short")
            state=json.loads((out/"observation.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"],"INCOMPLETE")
            self.assertEqual(state["stage"],"CONTEXT_INIT")
            self.assertEqual(state["layers"],52)
            self.assertIn("fixture interrupted",state["error"])
    def test_share_only_derived(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);(d/"worker.log").write_text("C:\\Users\\fixture\\secret.gguf\n",encoding="utf-8")
            (d/"observation.json").write_text("{}",encoding="utf-8")
            (d/"memory.csv").write_text("elapsed,available\n0,15",encoding="utf-8")
            (d/"model.gguf").write_text("never copy",encoding="utf-8")
            p=run.zip_result(d,"STOP",4*run.GIB,1,1,"fixture")
            with zipfile.ZipFile(p) as z:
                self.assertEqual(set(z.namelist()),{"run.json","observation.json","memory.csv","diagnostic_tail.txt"})
                self.assertNotIn("secret.gguf",z.read("diagnostic_tail.txt").decode())
if __name__=="__main__":unittest.main(verbosity=2)
