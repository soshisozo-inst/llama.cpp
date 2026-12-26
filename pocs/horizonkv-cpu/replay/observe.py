#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only attention concentration probe for the exact llama.cpp b13604 Windows CPU ABI."""
from __future__ import annotations
import argparse, csv, ctypes as C, hashlib, json, math, os, re, statistics, struct, sys, time
import capture
from pathlib import Path

BASE_COMMIT = "eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d"
GIB = 1024**3
THREADS = 8
# (n_ctx, n_batch, n_ubatch, tokens, variant, repeat for logits parity)
PROFILES = {
    "probe": (512, 64, 32, 0, "A", False),
    "short": (512, 64, 32, 320, "A", False),
    "medium": (2048, 64, 32, 2000, "A", False),
    "long": (4096, 64, 32, 4000, "B", False),
    "parity": (512, 64, 32, 320, "A", True),
    "replay": (2048, 64, 32, 2000, "A", False),
    "replay_long": (4096, 64, 32, 4000, "B", False),
}
HOT, SINK = 512, 4
KS = (32, 64, 128, 256)
P = C.c_void_p
I = C.c_int32
U = C.c_uint32
S = C.c_size_t
F = C.c_float
B = C.c_bool

# Layouts from include/llama.h at BASE_COMMIT. No implicit packing.
class ModelParams(C.Structure):
    _fields_ = [
        ("devices", P), ("tensor_buft_overrides", P),
        ("n_gpu_layers", I), ("split_mode", I), ("load_mode", I),
        ("lazy_mode", I), ("main_gpu", I), ("tensor_split", P),
        ("progress_callback", P), ("progress_callback_user_data", P), ("kv_overrides", P),
        ("vocab_only", B), ("check_tensors", B), ("use_extra_bufts", B),
        ("no_host", B), ("no_alloc", B), ("load_mtp", B),
    ]

class ContextParams(C.Structure):
    _fields_ = [
        (x, U) for x in ("n_ctx", "n_batch", "n_ubatch", "n_seq_max", "n_rs_seq",
                         "n_outputs_max", "n_outputs_max_per_seq")
    ] + [(x, I) for x in ("n_threads", "n_threads_batch", "ctx_type", "rope_scaling_type",
                          "pooling_type", "attention_type", "flash_attn_type")
    ] + [(x, F) for x in ("rope_freq_base", "rope_freq_scale", "yarn_ext_factor",
                          "yarn_attn_factor", "yarn_beta_fast", "yarn_beta_slow")
    ] + [
        ("yarn_orig_ctx", U), ("cb_eval", P), ("cb_eval_user_data", P),
        ("type_k", I), ("type_v", I), ("moe_cache_size", S), ("moe_cache_cpu_share", F),
        ("kv_offload_dir", P), ("abort_callback", P), ("abort_callback_data", P),
        ("embeddings", B), ("offload_kqv", B), ("no_perf", B), ("op_offload", B),
        ("swa_full", B), ("kv_unified", B), ("samplers", P), ("n_samplers", S), ("ctx_other", P),
    ]

class TensorPrefix(C.Structure):
    # Only fields through src[] are accessed, not private backend storage.
    _fields_ = [("type", I), ("buffer", P), ("ne", C.c_int64 * 4),
                ("nb", S * 4), ("op", I), ("op_params", I * 16),
                ("flags", I), ("src", P * 10)]

CALLBACK = C.CFUNCTYPE(B, P, B, P)

def check_layout():
    if C.sizeof(P) != 8:
        raise RuntimeError("64-bit Python required")
    # Exact x86-64 sizes/offsets verified against pinned headers.
    expected = {
        ModelParams: (80, {"devices":0, "n_gpu_layers":16, "tensor_split":40, "vocab_only":72, "load_mtp":77}),
        ContextParams: (184, {"n_ctx":0,"cb_eval":88,"type_k":104,"moe_cache_size":112,
                              "abort_callback":136,"embeddings":152,"samplers":160,"ctx_other":176}),
        TensorPrefix: (232, {"ne":16,"nb":48,"op":80,"src":152}),
    }
    for cls,(size,offsets) in expected.items():
        if C.sizeof(cls) != size or any(getattr(cls,k).offset != v for k,v in offsets.items()):
            raise RuntimeError("ABI layout mismatch: "+cls.__name__)

FIELDS = ("case","history","query","layer","head","key_slots","valid_keys","mask_class",
          "ordered_prefix","prob_sum","entropy_effective","k98","k99","max_prob",
          "oracle_top32_mass","oracle_top64_mass","oracle_top128_mass","oracle_top256_mass",
          "oracle_top512_mass","hot_sink_mass","hot_sink_count",
          "cold32_mass","cold32_count","cold64_mass","cold64_count",
          "cold128_mass","cold128_count","cold256_mass","cold256_count",
          "adaptive_k98","adaptive_mass","adaptive_count","adaptive_ratio","oracle_status")

def probability_metrics(weights, valid, history):
    """Pure oracle: all weights already computed. No approximate lookup, no timing claim."""
    n = len(weights)
    if not valid or any(i<0 or i>=n for i in valid) or len(set(valid))!=len(valid):
        raise ValueError("invalid mask")
    if any(not math.isfinite(x) or x < -1e-7 for x in weights):
        raise ValueError("invalid softmax")
    allowed = set(valid)
    masked = math.fsum(max(0.0,w) for i,w in enumerate(weights) if i not in allowed)
    total = math.fsum(max(0.0,weights[i]) for i in valid)
    if masked > 1e-5 or not 0.995 <= total <= 1.005:
        raise ValueError(f"softmax/mask mismatch sum={total:.7f} masked={masked:.7f}")
    w = [max(0.0,x)/total for x in weights]
    ranked = sorted(valid,key=lambda i:(-w[i],i))
    pref=[0.0]
    for i in ranked: pref.append(pref[-1]+w[i])
    def top(k): return min(1.0,pref[min(k,len(valid))])
    def need(th):
        return next((k for k,x in enumerate(pref) if x>=th),len(valid))
    entropy=-math.fsum(w[i]*math.log(w[i]) for i in valid if w[i]>0)
    # Only fresh, unshifted single-sequence histories with contiguous full support
    # may interpret cache slot index as arrival position. Do not infer this for SWA.
    ordered = valid == list(range(history))
    out={"key_slots":n,"valid_keys":len(valid),
         "mask_class":"all_history" if len(valid)==history else "windowed",
         "ordered_prefix":int(ordered),"prob_sum":total,
         "entropy_effective":math.exp(entropy),"k98":need(.98),"k99":need(.99),
         "max_prob":w[ranked[0]]}
    for k in (*KS,512): out[f"oracle_top{k}_mass"]=top(k)
    for key in ("hot_sink_mass","hot_sink_count","adaptive_k98","adaptive_mass","adaptive_count","adaptive_ratio"):
        out[key]=None
    for k in KS:
        out[f"cold{k}_mass"]=out[f"cold{k}_count"]=None
    if not ordered:
        out["oracle_status"]="NO_ORDERED_PREFIX"
        return out
    hot=set(range(min(SINK,history))) | set(range(max(0,history-HOT),history))
    cold=[i for i in ranked if i not in hot]
    def mass(ids): return min(1.0,math.fsum(w[i] for i in ids))
    out["hot_sink_mass"]=mass(hot); out["hot_sink_count"]=len(hot)
    # Reproduce PoC 0.1's +/- neighbors: offsets -1..4 around exact cold top-k.
    options=[(0,hot)]
    for k in KS:
        selected=set(hot)
        for i in cold[:k]:
            selected.update(j for j in range(i-1,i+5) if j in allowed)
        out[f"cold{k}_mass"]=mass(selected);out[f"cold{k}_count"]=len(selected)
        options.append((k,selected))
    # Prespecified admissibility screen: mass >=98%, keep <=50% of valid positions.
    picked=next(((k,ids) for k,ids in options if mass(ids)>=.98 and len(ids)*2<=history),None)
    if picked:
        k,ids=picked
        out.update(adaptive_k98=k,adaptive_mass=mass(ids),adaptive_count=len(ids),adaptive_ratio=len(ids)/history,
                   oracle_status="ORACLE_ELIGIBLE")
    elif len(hot)*2>history:
        out["oracle_status"]="NO_ROOM_HOT512"
    else:
        out["oracle_status"]="NO_CANDIDATE_AT_SCREEN"
    return out

def report_rows(rows):
    result=[]
    for case,history,query in sorted({(r["case"],r["history"],r["query"]) for r in rows}):
        group=[r for r in rows if (r["case"],r["history"],r["query"])==(case,history,query)]
        for mask_class in sorted({r["mask_class"] for r in group}):
            g=[r for r in group if r["mask_class"]==mask_class]
            ordered=[r for r in g if r["ordered_prefix"]==1]
            eligible=[r for r in ordered if r["oracle_status"]=="ORACLE_ELIGIBLE"]
            per_layer={}
            for row in g: per_layer.setdefault(row["layer"],[]).append(row)
            result.append(dict(case=case,history=history,query=query,mask_class=mask_class,
                layer_count=len(per_layer),head_rows=len(g),ordered_rows=len(ordered),
                valid_keys_min=min(r["valid_keys"] for r in g),valid_keys_max=max(r["valid_keys"] for r in g),
                k98_median=statistics.median(r["k98"] for r in g),k98_max=max(r["k98"] for r in g),
                k99_median=statistics.median(r["k99"] for r in g),k99_max=max(r["k99"] for r in g),
                cold32_mass_min=min((r["cold32_mass"] for r in ordered),default=None),
                cold32_mass_median=statistics.median([r["cold32_mass"] for r in ordered]) if ordered else None,
                adaptive_eligible_heads=len(eligible),
                adaptive_eligible_ratio=len(eligible)/len(ordered) if ordered else None,
                adaptive_eligible_layers=sum(all(r["oracle_status"]=="ORACLE_ELIGIBLE" for r in layer) for layer in per_layer.values()),
                median_kept_ratio=statistics.median([r["adaptive_ratio"] for r in eligible]) if eligible else None))
    return result

def self_test():
    check_layout()
    n=2000
    x=probability_metrics([1/n]*n,list(range(n)),n)
    assert x["k98"] in (1960,1961) and x["oracle_status"]=="NO_CANDIDATE_AT_SCREEN"
    p=[0.01/(n-1)]*n;p[120]=.99
    x=probability_metrics(p,list(range(n)),n)
    assert x["adaptive_k98"]==32 and x["adaptive_mass"]>=.99 and x["adaptive_ratio"]<.5
    x=probability_metrics([1/320]*320,list(range(320)),320)
    assert x["oracle_status"]=="NO_ROOM_HOT512"
    p=[0]*n
    for i in range(200,300):p[i]=.01
    x=probability_metrics(p,list(range(200,300)),n)
    assert x["mask_class"]=="windowed" and x["adaptive_ratio"] is None
    try: probability_metrics([.5,.5], [0],1)
    except ValueError: pass
    else: raise AssertionError("masked weights accepted")
    print("SELF_TEST_OK: ABI layout / diffuse / needle / short / window / bad mask")

class API:
    def __init__(self,folder:Path):
        check_layout()
        if os.name!="nt":raise RuntimeError("native Windows CPU DLL only")
        self.dll_dir=os.add_dll_directory(str(folder))
        self.libs=[C.CDLL(str(folder/x)) for x in ("ggml-base.dll","ggml.dll","llama.dll")]
        def bind(name,restype,*args):
            for lib in reversed(self.libs):
                try: f=getattr(lib,name)
                except AttributeError:continue
                f.restype=restype;f.argtypes=list(args);setattr(self,name,f);return
            raise RuntimeError("b13604 export missing: "+name)
        for name in ("llama_version","ggml_commit"):bind(name,C.c_char_p)
        bind("ggml_backend_load_all_from_path",None,C.c_char_p)
        bind("ggml_backend_dev_count",S);bind("ggml_backend_dev_get",P,S)
        bind("ggml_backend_dev_type",I,P);bind("ggml_backend_dev_name",C.c_char_p,P)
        bind("llama_backend_init",None);bind("llama_backend_free",None)
        bind("llama_model_default_params",ModelParams)
        bind("llama_context_default_params",ContextParams)
        bind("llama_model_load_from_file",P,C.c_char_p,ModelParams)
        bind("llama_model_free",None,P);bind("llama_init_from_model",P,P,ContextParams)
        bind("llama_free",None,P)
        for name in ("llama_model_n_layer","llama_model_n_layer_swa","llama_model_n_head","llama_model_n_head_kv","llama_model_n_swa","llama_vocab_n_tokens"):
            bind(name,I,P)
        for name in ("llama_model_get_vocab","llama_get_memory"):bind(name,P,P)
        bind("llama_model_meta_val_str",I,P,C.c_char_p,P,S)
        bind("llama_n_ctx",U,P);bind("llama_n_batch",U,P);bind("llama_n_ubatch",U,P)
        bind("llama_n_threads",I,P);bind("llama_n_threads_batch",I,P)
        bind("llama_memory_clear",None,P,B)
        bind("llama_tokenize",I,P,C.c_char_p,I,C.POINTER(I),I,B,B)
        bind("llama_vocab_is_eog",B,P,I)
        bind("llama_batch_ext_init",P,P)
        for name in ("llama_batch_ext_free","llama_batch_ext_clear"):bind(name,None,P)
        bind("llama_batch_ext_add_token",I,P,I,I)
        bind("llama_batch_ext_set_pos",B,P,I,C.POINTER(I))
        bind("llama_batch_ext_set_output_logits",B,P,I,B)
        bind("llama_process",I,P,I,P)
        bind("llama_synchronize",None,P);bind("llama_get_logits_ith",C.POINTER(F),P,I)
        bind("ggml_get_name",C.c_char_p,P);bind("ggml_nbytes",S,P)
        bind("ggml_backend_tensor_get",None,P,P,S,S)
        bind("ggml_op_desc",C.c_char_p,P)
        self.ggml_backend_load_all_from_path(os.fsencode(folder))
        devices=[]
        for i in range(self.ggml_backend_dev_count()):
            dev=self.ggml_backend_dev_get(i)
            devices.append({"name":self.ggml_backend_dev_name(dev).decode(errors="replace"),"type":self.ggml_backend_dev_type(dev)})
        # Type 0 is CPU; allow only explicitly host-side BLAS/AMX accelerators.
        if not any(d["type"]==0 for d in devices) or any(
            d["type"]!=0 and not (d["type"]==3 and d["name"].upper() in ("BLAS","AMX")) for d in devices
        ):raise RuntimeError("CPU-only backend validation failed: "+str(devices))
        self.devices=devices
        self.llama_backend_init()
        p=self.llama_model_default_params();q=self.llama_context_default_params()
        if p.n_gpu_layers!=-1 or p.load_mode!=-1 or q.n_ctx!=512 or q.n_batch!=2048 or q.n_ubatch!=512 or q.n_seq_max!=1 or q.flash_attn_type!=-1 or q.type_k!=1 or q.type_v!=1:
            raise RuntimeError("b13604 default-parameter ABI validation failed")
        self.model_defaults=p;self.ctx_defaults=q

    def row(self,ptr,head=0):
        if not ptr:raise ValueError("null tensor")
        t=C.cast(ptr,C.POINTER(TensorPrefix)).contents
        ne=tuple(t.ne);nb=tuple(t.nb)
        if not (1<=ne[0]<=8192 and ne[1]>=1 and 1<=ne[2]<=256 and ne[3]==1 and 0<=head<ne[2]):
            raise ValueError(f"unsupported tensor shape {ne}")
        if t.type==0:fmt,sz="f",4
        elif t.type==1:fmt,sz="e",2
        else:raise ValueError("unsupported tensor type "+str(t.type))
        if nb[0]!=sz:raise ValueError("non-contiguous key dimension")
        offset=head*nb[2]
        size=ne[0]*sz
        if offset+size>self.ggml_nbytes(ptr):raise ValueError("row exceeds tensor")
        buf=C.create_string_buffer(size)
        self.ggml_backend_tensor_get(ptr,buf,offset,size)
        return struct.unpack("<"+fmt*ne[0],buf.raw)

class Observer:
    def __init__(self,api,writer,file,replay=None):
        self.api=api;self.writer=writer;self.file=file;self.active=False;self.replay=replay
        self.case="";self.history=0;self.query=0;self.nlayer=0;self.nhead=0
        self.seen=set();self.rows=[];self.error=None
        self.cb=CALLBACK(self.call)
    def call(self,ptr,ask,user):
        try:
            if not self.active:return not ask
            name=self.api.ggml_get_name(ptr) or b""
            extra=re.fullmatch(rb"(kq|kqv)-(\d+)",name)
            if extra and self.replay and self.replay.want(extra[1].decode(),int(extra[2])):
                if ask:return True
                self.replay.event(extra[1].decode(),int(extra[2]),ptr)
                return True
            m=re.fullmatch(rb"kq_soft_max-(\d+)",name)
            if ask:return bool(m)
            if not m:return True
            layer=int(m[1])
            if layer in self.seen or not 0<=layer<self.nlayer:raise ValueError("duplicate/invalid attention layer")
            t=C.cast(ptr,C.POINTER(TensorPrefix)).contents
            ne=tuple(t.ne)
            if ne[1]!=1 or ne[2]!=self.nhead or ne[3]!=1:raise ValueError(f"unexpected query shape {ne}")
            if b"SOFT_MAX" not in self.api.ggml_op_desc(ptr).upper():raise ValueError("unexpected attention op")
            maskptr=t.src[1]
            if not maskptr:raise ValueError("attention mask missing")
            mask_meta=C.cast(maskptr,C.POINTER(TensorPrefix)).contents
            if mask_meta.ne[2]!=1:raise ValueError("head-specific masks unsupported")
            mask=self.api.row(maskptr,0)
            if len(mask)!=ne[0]:raise ValueError("key/mask shape mismatch")
            if any(v not in (0.0,-math.inf) for v in mask):raise ValueError("unexpected nonbinary Muse mask")
            valid=[i for i,v in enumerate(mask) if math.isfinite(v)]
            if not 0<len(valid)<=self.history:raise ValueError(f"unexpected visible keys {len(valid)} > {self.history}")
            if t.src[2]:raise ValueError("unexpected softmax sinks; mass renormalization unsupported")
            if self.replay:self.replay.event("kq_soft_max",layer,ptr,valid,self.history)
            for h in range(self.nhead):
                row=dict(case=self.case,history=self.history,query=self.query,layer=layer,head=h,
                         **probability_metrics(self.api.row(ptr,h),valid,self.history))
                self.writer.writerow(row);self.rows.append(row)
            self.file.flush();self.seen.add(layer)
            return True
        except BaseException as e:
            # ctypes suppresses callback exceptions. Record and fail the query outside C.
            self.error=f"{type(e).__name__}: {e}";self.active=False
            return not ask

    def arm(self,case,history,query):
        self.case=case;self.history=history;self.query=query
        self.seen=set();self.error=None;self.active=True

    def finish(self):
        self.active=False
        if self.error:raise RuntimeError(self.error)
        if self.seen != set(range(self.nlayer)):
            raise RuntimeError(f"incomplete Attention observation {len(self.seen)}/{self.nlayer}; Flash Attention/graph callback mismatch")

def tokenize(api,vocab,text,add_special):
    raw=text.encode("utf-8")
    n=max(64,len(raw)+32)
    out=(I*n)();r=api.llama_tokenize(vocab,raw,len(raw),out,n,add_special,False)
    if r<0:
        n=-r
        if n>100000:raise ValueError("tokenization limit")
        out=(I*n)();r=api.llama_tokenize(vocab,raw,len(raw),out,n,add_special,False)
    if r<=0 or r>n:raise ValueError("tokenization failed")
    return list(out[:r])

def prompt_tokens(api,vocab,n,variant):
    """Synthetic JP only; deterministic exact token counts (token-level concatenation)."""
    if variant=="A":
        start="あなたはメールの期限判定を行う補助システムです。受信者本人への有効な期限だけを判定してください。\n"
        tail="\n【最新メール】担当者各位。前回の12月10日の提出予定は撤回します。佐藤さんは資料を12月29日までに提出してください。受信者：佐藤。\n質問：受信者に有効な提出期限はいつですか？\n回答："
    else:
        start="以下は架空の社内メールの履歴です。送信者と受信者の役割、変更・緊急性を区別してください。\n"
        tail="\n【最新メール】田中さん、12月28日の会議は開催します。私の資料送付は12月30日を予定しています。以前お願いした1月5日の確認は不要になりました。受信者：田中。\n質問：受信者への有効な期限がありますか？\n回答："
    filler="\n".join(f"記録{i:02d}：部署間の引継ぎについて。担当区分を整理し、打合せの要点や連絡手順を確認しました。議事メモは共有フォルダに保管しました。写しは参照用であり提出依頼ではありません。" for i in range(40))
    a=tokenize(api,vocab,start,True);b=tokenize(api,vocab,tail,False);mid=tokenize(api,vocab,filler,False)
    needed=n-len(a)-len(b)
    if needed<0:raise ValueError("prompt target too small")
    return a+(mid*((needed+len(mid)-1)//len(mid)))[:needed]+b

def emit(msg):print("HKV_PROGRESS "+msg,flush=True)
def digest_logits(api,ctx,nv):
    ptr=api.llama_get_logits_ith(ctx,-1)
    if not ptr:raise RuntimeError("no logits")
    raw=C.string_at(ptr,nv*4)
    vals=struct.unpack("<"+"f"*nv,raw)
    if any(not math.isfinite(v) for v in vals):raise RuntimeError("non-finite logits")
    return hashlib.sha256(raw).hexdigest(),max(range(nv),key=vals.__getitem__),vals

def atomic_json(path,data):
    """Keep the last complete checkpoint readable if the supervisor kills the worker."""
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.flush()
    os.replace(tmp,path)

def run_worker(folder,model_path,out,mode):
    n_ctx,n_batch,n_ubatch,target,variant,parity=PROFILES[mode]
    api=API(folder)
    data={"base_commit":BASE_COMMIT,"llama_version":api.llama_version().decode(errors="replace"),
          "ggml_commit":api.ggml_commit().decode(errors="replace"),"devices":api.devices,
          "config":dict(n_ctx=n_ctx,n_batch=n_batch,n_ubatch=n_ubatch,threads=THREADS,flash_attention=False,
                        kv="f16/f16",swa_full=False,load_mode="mmap",repack=False,ngl=0),
          "kit_version":"0.3","mode":mode,"status":"INCOMPLETE","stage":"RUNTIME_READY","cases":[]}
    def save(stage=None):
        if stage is not None:data["stage"]=stage
        atomic_json(out/"observation.json",data)
    save()
    if mode=="probe":
        data["status"]="PROBE_OK";save("PROBE_OK");api.llama_backend_free();return
    model=ctx=batch=None
    try:
        mp=api.model_defaults;cp=api.ctx_defaults
        no_devices=(P*1)()
        mp.devices=C.cast(no_devices,P);mp.n_gpu_layers=0;mp.load_mode=1;mp.use_extra_bufts=False
        save("MODEL_LOAD");emit("Muse IQ3_M 読込 (mmap / no repack)")
        model=api.llama_model_load_from_file(os.fsencode(model_path),mp)
        if not model:raise RuntimeError("model load failed")
        meta=C.create_string_buffer(256)
        api.llama_model_meta_val_str(model,b"general.architecture",meta,len(meta))
        data["architecture"]=meta.value.decode(errors="replace")
        nlayer=api.llama_model_n_layer(model);nhead=api.llama_model_n_head(model)
        data.update(layers=nlayer,heads=nhead,kv_heads=api.llama_model_n_head_kv(model),
                    swa_layers=api.llama_model_n_layer_swa(model),swa_window=api.llama_model_n_swa(model))
        save("MODEL_READY")
        if data["architecture"]!="muse-glimmer" or nlayer!=52 or not 1<=nhead<=256:
            raise RuntimeError("unexpected model architecture")
        vocab=api.llama_model_get_vocab(model)
        if not vocab:raise RuntimeError("null vocabulary")
        nv=api.llama_vocab_n_tokens(vocab)
        if not 1<=nv<=1000000:raise RuntimeError("unexpected vocabulary")
        with (out/"attention.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();f.flush()
            replay=capture.ReplayCapture(api,TensorPrefix,out) if mode.startswith("replay") else None
            obs=Observer(api,writer,f,replay);obs.nlayer=nlayer;obs.nhead=nhead
            cp.n_ctx=n_ctx;cp.n_batch=n_batch;cp.n_ubatch=n_ubatch;cp.n_threads=THREADS;cp.n_threads_batch=THREADS
            cp.n_seq_max=1;cp.flash_attn_type=0;cp.offload_kqv=False;cp.op_offload=False
            cp.swa_full=False;cp.no_perf=True;cp.n_outputs_max=1;cp.n_outputs_max_per_seq=1
            cp.cb_eval=C.cast(obs.cb,P)
            save("CONTEXT_INIT");emit(f"文脈 {n_ctx} / batch {n_batch} / ubatch {n_ubatch} / 8 threads")
            ctx=api.llama_init_from_model(model,cp)
            if not ctx:raise RuntimeError("context init failed")
            data["effective_context"]=dict(n_ctx=api.llama_n_ctx(ctx),n_batch=api.llama_n_batch(ctx),n_ubatch=api.llama_n_ubatch(ctx),threads=api.llama_n_threads(ctx),threads_batch=api.llama_n_threads_batch(ctx))
            if tuple(data["effective_context"].values())!=(n_ctx,n_batch,n_ubatch,THREADS,THREADS):
                raise RuntimeError("effective context/batch/threads differs")
            save("CONTEXT_READY")
            batch=api.llama_batch_ext_init(ctx)
            if not batch:raise RuntimeError("batch init failed")
            mem=api.llama_get_memory(ctx)
            if not mem:raise RuntimeError("no context memory")
            def decode(tokens,start,want_logits):
                api.llama_batch_ext_clear(batch)
                for j,tok in enumerate(tokens):
                    idx=api.llama_batch_ext_add_token(batch,0,tok)
                    if idx!=j or not api.llama_batch_ext_set_pos(batch,idx,C.byref(I(start+j))) or not api.llama_batch_ext_set_output_logits(batch,idx,want_logits and j==len(tokens)-1):
                        raise RuntimeError("batch setup failed")
                rc=api.llama_process(ctx,1,batch)
                if rc!=0:raise RuntimeError("decode returned "+str(rc))
                api.llama_synchronize(ctx)
            def prefill_last(tokens,case,observe):
                api.llama_memory_clear(mem,False)
                obs.active=False;obs.error=None
                kind="OBS" if observe else "CONTROL"
                data["prefill_completed"]=0
                save(kind+"_PREFILL")
                t0=time.perf_counter()
                for offset in range(0,len(tokens)-1,n_batch):
                    chunk=tokens[offset:min(offset+n_batch,len(tokens)-1)]
                    decode(chunk,offset,False)
                    data["prefill_completed"]=offset+len(chunk)
                    if offset==0 or (offset//n_batch)%4==3 or data["prefill_completed"]==len(tokens)-1:
                        save();emit(f"{case} {kind}: prefill {data['prefill_completed']}/{len(tokens)}")
                before=time.perf_counter()-t0
                save(kind+"_LAST_QUERY")
                if observe:obs.arm(case,len(tokens),0)
                t1=time.perf_counter();decode(tokens[-1:],len(tokens)-1,True)
                if observe:obs.finish()
                last=time.perf_counter()-t1
                # Short/medium/long only need the last Attention query. No generation
                # or Python copy of the logits is needed for this diagnostic.
                return before,last,digest_logits(api,ctx,nv) if parity else None
            case=f"{variant}{target}"
            tokens=prompt_tokens(api,vocab,target,variant)
            if len(tokens)!=target or len(tokens)>n_ctx:raise RuntimeError("invalid prompt length")
            data["target_case"]=case;data["target_tokens"]=target
            emit(case+" 実Attention観測（最後の入力1トークンのみ）")
            before,last,logits=prefill_last(tokens,case,True)
            item=dict(case=case,input_tokens=target,prefill_seconds=before,last_probe_seconds=last,queries=1,
                      logits_parity_requested=parity,logits_parity_completed=False)
            data["cases"].append(item);data["summary"]=report_rows(obs.rows)
            data["attention_complete"]=True
            if replay:
                data["replay_capture"]=replay.summary()
                emit(f"QKV capture {len(replay.completed)}/{len(capture.LAYERS)} layers (local only)")
            save("ATTENTION_COMPLETE")
            if replay and not data["replay_capture"]["complete"]:
                raise RuntimeError("QKV capture incomplete; see capture errors (no replay)")
            emit(f"{case}: {nlayer}層 × {nhead}ヘッド 観測完了")
            if parity:
                emit(case+" callback非採取対照（追加工程）")
                _,_,baseline=prefill_last(tokens,case,False)
                delta=max(abs(a-b) for a,b in zip(baseline[2],logits[2]))
                item["observation_parity"]=dict(bitwise=baseline[0]==logits[0],
                    argmax_same=baseline[1]==logits[1],max_abs_logit_delta=delta)
                item["logits_parity_completed"]=True
                save("PARITY_COMPLETE")
                if not item["observation_parity"]["argmax_same"] or delta>1e-3:
                    raise RuntimeError("observed/unobserved comparison differs")
            # Do not store logits, generated text, Q/K/V, or raw probability rows.
            data["status"]="COMPLETE";save("COMPLETE")
    except BaseException as e:
        data["error"]=f"{type(e).__name__}: {e}";save();raise
    finally:
        if batch:api.llama_batch_ext_free(batch)
        if ctx:api.llama_free(ctx)
        if model:api.llama_model_free(model)
        api.llama_backend_free()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--runtime",type=Path);ap.add_argument("--model",type=Path);ap.add_argument("--out",type=Path)
    ap.add_argument("--mode",choices=tuple(PROFILES));a=ap.parse_args()
    if a.self_test:self_test();return
    if not a.runtime or not a.out or not a.mode or (a.mode!="probe" and not a.model):ap.error("worker arguments missing")
    run_worker(a.runtime,a.model,a.out,a.mode)
if __name__=="__main__":main()
