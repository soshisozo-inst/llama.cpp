# HorizonKV CPU experiment 0.2: real Attention concentration

This is a **diagnostic**, not HorizonKV integration or a new inference engine.
It observes the real post-mask softmax tensor in the pinned llama.cpp CPU implementation without writing to any tensor.
The baseline is b13604, commit eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d.
This program is specific to that build's Windows x64 ABI. It must not be used with a different DLL version.

## Usage

Requirements: Windows x64, 64-bit CPython (3.10+), the previously acquired official b13604 CPU archive and the already acquired Muse Glimmer 1.5 30B UD-IQ3_M GGUF. No packages, C++ toolchain, internet access or GPU are needed. The launcher validates both SHA-256 digests before use and privately extracts the pinned CPU archive; it does not modify existing installations or start/stop other services.

```powershell
python run.py --mode probe --archive "C:\path\llama-b13604-bin-win-cpu-x64.zip"
python run.py --mode pilot --archive "C:\path\llama-b13604-bin-win-cpu-x64.zip" --model "C:\path\Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf"
python test_probe.py
```

Use the launcher; do not invoke the ctypes worker directly against unverified DLLs. The probe checks dynamic exports, CPU device enumeration and C API defaults without loading the model. The launcher terminates its own isolated worker on observed Windows available physical memory below 4 GiB or Ctrl+C. It warns if model startup begins below 17 GiB. The 200 ms monitor is not a hard real-time memory guarantee.

Pilot: two synthetic Japanese cases at 320 and 2000 tokens (same template); compare the short case's observed/unobserved logits, then collect the last prompt query and up to two greedy continuation queries per case. Extended: different template at 320, 2000 and 4000 tokens. Raw prompt text is synthetic; tokens are concatenated to an exact length, not the serving chat template. Each prompt uses a cleared memory state. No web requests or external tools; no model outputs are executed.

Diagnostic conditions: n_ctx=4096, CPU 8 threads, batch=256, ubatch=128, mmap, no repack, F16 K/V, SWA full off, no GPU/op/KV offload, Flash Attention **off**. FA off is required to expose kq_soft_max tensors. Observed execution is intentionally different from a typical fused server path; timings are diagnostic only.

## Measurements and decision

- Positions are read from the actual mask, not inferred from tensor extent (padding is explicitly excluded).
- All real post-softmax query heads of all 52 layers are observed at each single-token query; stop if coverage or tensor ABI/shape validation fails. No raw Q/K/V, logits, tokens or full probability vectors are stored.
- Report K98/K99 (minimum number of highest-probability valid positions needed for 98%/99% mass), effective support, exact top-k mass, and observed mask support per head. Mask classes are observed support (all history vs windowed), not architecture layer labels.
- With a fresh, unshifted, single sequence and a verified contiguous prefix of visible slots, compare the recent 512 + first 4 + exact cold top-K (K=32,64,128,256, neighbor offsets -1..4) selection. Do not interpret slot order for masked/wrapped windows.
- The oracle screen accepts a candidate only when retained mass >=0.98 and kept slots <=50% of valid history. Count eligible heads and layers (all heads eligible), and report eligible head fraction/retained ratio; no speedup claim, index cost, real candidate retrieval or V/output error is measured. Oracle uses all weights, so it cannot be a runtime optimization by itself. No threshold change to make the old synthetic test pass.
- 320 tokens is the workload-sized reference; recent-512 alone covers it. If most real long-context layers/heads cannot pass the oracle screen, fixed sparse Attention is not worth integrating at those lengths. If promising, next capture actual Q/K/V on a bounded subset to study approximate candidate recall, V-vector errors, and real CPU kernel timings against optimized exact Attention. Separately pass model-output and task-accuracy tests before deployment.

The share archive contains derived CSV/JSON, run status and a bounded redacted diagnostic tail; raw logs remain local. Review before sharing. Partial rows from STOP/ERROR are not complete observations. The observer does not send network traffic.

## Validation status

The x86-64 layout/offsets were checked against the pinned public C headers using GCC. Pure-metric, callback/stride, archive safety and share-archive tests passed in the development Linux environment. The original Windows b13604 DLL, actual model and real callback execution were not available there; the native probe and model run on the target machine are still required. This limitation is intentional: no unverified custom binary is distributed.

Relevant pinned source:
- [llama.h](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/include/llama.h)
- [ggml.h](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/ggml/include/ggml.h)
- [Muse Glimmer model graph](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/models/muse-glimmer.cpp)
- [Attention graph](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/llama-graph.cpp)
- [Scheduler callback contract](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/ggml/include/ggml-backend.h)

No upstream submission implied.
