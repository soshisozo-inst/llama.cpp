# SPDX-License-Identifier: MIT
"""All fixtures here are generated synthetic data. Requires a built binary on Linux."""
import array
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import launcher as l
import report

ROOT=Path(__file__).resolve().parent

def make_data(old):
    run=old/"results"/"20260101-000000-000000"
    files=run/"local_replay"
    files.mkdir(parents=True)
    (run/"observation.json").write_text(json.dumps(dict(status="COMPLETE",target_case="A2000",target_tokens=2000,
        replay_capture=dict(complete=True,errors=[]))),encoding="utf-8")
    # Use an analytic distribution with varying first coordinate and distinct GQA groups.
    n,d,dv=2000,32,9
    scale=1/math.sqrt(d)
    for layer,path in zip(l.LAYERS,l.layers(files)):
        with path.open("wb") as f:
            f.write(l.HEADER.pack(b"HKV030\0\0",layer,n,d,dv,32,2,1,scale))
            q=[(1+h%4)*.5 for h in range(32)]
            k=[[6+g if i==4 else -2*(i%3) for i in range(n)] for g in range(2)]
            v=[[(g+1)*(1+i%5)*.05 for i in range(n)] for g in range(2)]
            def save(a):array.array("f",a).tofile(f)
            save(a if j==0 else 0 for a in q for j in range(d))
            save(a if j==0 else 0 for b in k for a in b for j in range(d))
            save(a for b in v for a in b for j in range(dv))
            probs=[];outs=[]
            for h in range(32):
                g=h//16
                z=[math.exp(q[h]*w*scale) for w in k[g]];s=sum(z)
                p=[a/s for a in z];probs.extend(p)
                outs.extend([sum(a*b for a,b in zip(v[g],p))]*dv)
            save(probs);save(outs)
    return files

@unittest.skipUnless(sys.platform.startswith("linux") and (ROOT/"bench-linux-x64").is_file(),"build Linux binary first")
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix="hkv04 test space ")
        cls.work=Path(cls.tmp.name)
        cls.files=make_data(cls.work/"old")
        cls.out=cls.work/"out"
        cls.out.mkdir()
        cmd=[str(ROOT/"bench-linux-x64"),*map(str,l.layers(cls.files))]
        cls.raw=subprocess.check_output(cmd)
        (cls.out/"bench.csv").write_bytes(cls.raw)
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_complete_replay_and_old_read_only(self):
        temp=self.work/"test launcher"
        temp.mkdir()
        for name in ("bench-linux-x64","bench-linux-x64.sha256","run_wsl.sh"):
            shutil.copyfile(ROOT/name,temp/name)
        before=l.fingerprint(self.files)
        def command(mode,out,folder,digest):
            return ["bash",str(temp/"run_wsl.sh"),mode,str(out),str(folder),digest]
        with patch.object(l,"ROOT",temp),patch.object(l,"free_ram",return_value=5*l.GIB),patch.object(l,"command",command),contextlib.redirect_stdout(io.StringIO()):
            out,st=l.measure("replay",self.files)
        self.assertEqual(st["status"],"COMPLETE",st)
        self.assertEqual(before,l.fingerprint(self.files))
        with zipfile.ZipFile(out/"HKV_04_share.zip") as z:
            self.assertEqual(set(z.namelist()),{"status.json","summary.md","summary.json","bench.csv"})
            self.assertNotIn(str(self.files).encode(),b"".join(z.read(n) for n in z.namelist()))
            data=json.loads(z.read("summary.json"))
            for m in report.DENSE:
                self.assertEqual(data["overall"]["methods"][m]["quality_passed"],192)
            self.assertEqual(len(z.read("bench.csv").splitlines()),1153)

    def test_invalid_csv(self):
        lines=self.raw.splitlines()
        for i,records in enumerate([lines[:-1],lines+[lines[-1]],lines[:1]+[lines[1].replace(b"dense03",b"unknown")]+lines[2:]]):
            p=self.work/f"invalid{i}.csv";p.write_bytes(b"\n".join(records))
            with self.assertRaises(ValueError):report.read(p,False)

    def test_does_not_count_layer_32_times(self):
        rows,layers=report.read(self.out/"bench.csv",False)
        for (layer,m,h),row in rows.items():
            for k in report.TIMES:row[k]=dict(dense03=4,guard03=6,dense1=3,dense4=2,strict4=1.9,adaptive4=1)[m]
            row["ok"]=True
            if m=="strict4" or m=="adaptive4":row["kept"]=20
        d=report.aggregate(rows,layers,False)["methods"]
        self.assertEqual(d["dense4"]["ms"],12)
        self.assertEqual(d["dense4"]["gate"],"LAB_CANDIDATE")
        self.assertEqual(d["strict4"]["gate"],"NO_PASS")
        self.assertEqual(d["adaptive4"]["gate"],"LAB_CANDIDATE")
        for k in report.TIMES[:4]:rows[0,"adaptive4",0][k]=12
        self.assertEqual(report.aggregate(rows,layers,False)["methods"]["adaptive4"]["gate"],"NO_PASS")
        rows[0,"adaptive4",0]["ok"]=False
        self.assertEqual(report.aggregate(rows,layers,False)["methods"]["adaptive4"]["gate"],"QUALITY")
        rows[1,"dense03",1]["ok"]=False
        self.assertEqual(report.aggregate(rows,layers,False)["methods"]["adaptive4"]["gate"],"REF_MISMATCH")

    def test_synthetic_never_accepted(self):
        t=self.work/"synthetic";t.mkdir()
        (t/"bench.csv").write_bytes(subprocess.check_output([str(ROOT/"bench-linux-x64"),"--synthetic"]))
        with contextlib.redirect_stdout(io.StringIO()):s=report.create(t,True)
        for v in s["overall"]["methods"].values():self.assertEqual(v["gate"],"SYNTHETIC")

    def test_reject_corrupt_or_extra_layer(self):
        p=self.work/"broken.hkv";p.write_bytes(b"HKV030")
        paths=l.layers(self.files)
        for bad in (p,paths[0]):
            r=subprocess.run([str(ROOT/"bench-linux-x64"),str(bad),*map(str,paths[:-1])],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            self.assertNotEqual(r.returncode,0)

if __name__=="__main__":unittest.main(verbosity=2)
