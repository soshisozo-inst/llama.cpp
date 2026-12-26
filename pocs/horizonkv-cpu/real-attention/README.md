# HorizonKV CPU experiment 0.2.1: low-memory real Attention diagnostic

**Read-only diagnostic, not an accelerated inference engine.** Uses the exact pinned llama.cpp b13604 Windows x64 CPU ABI and the existing Muse Glimmer 1.5 30B UD-IQ3_M GGUF. The graph's real masked softmax tensors are observed without changing weights or tensors. No external downloads, installs, services, new DLLs, GPU, OS configuration changes or model conversion.

## Why 0.2.1

The real-model diagnostic first needs a single successful smartly bounded context run. Instead of allocating the 4096-token context and replaying a short prompt twice before capturing any usable data, 0.2.1 runs one context depth per process, cuts batch/ubatch to 64/32, and captures the last input token before any optional repeat. The latest complete metadata and stage are saved atomically. Windows available-memory safety remains at 4 GiB; the polling interval is 50 ms, and a memory timeline includes optional child working set/private memory. Monitoring is sampled, not a hard real-time guarantee. This is expected to reduce KV/compute allocations, but the model weight footprint still dominates; the result may still stop. No automatic fallback or retry.

## Usage

64-bit CPython (3.10+) on Windows. The existing pinned CPU release archive and existing GGUF are verified against known SHA-256 digests before use. The archive is privately extracted, not installed globally. Do not invoke the worker directly with different DLLs.

| Menu | Mode | Tokens | Context | Batch / ubatch | Observation |
|---|---|---:|---:|---|---|
| 1 | short | 320 | 512 | 64 / 32 | Last input query, once |
| 2 | medium | 2000 | 2048 | 64 / 32 | Last input query, once |
| 3 | long | 4000 | 4096 | 64 / 32 | Last input query, once |
| C | parity | 320 | 512 | 64 / 32 | Observe first, then replay without capture |
| P | probe | - | - | - | No model load |
| M | memory | - | - | - | Current Windows available RAM |
| T | self-test | - | - | - | No model/library |

Run 1 first; after it completes, run 2. Run C if enough RAM is available, and 3 only after 2. Each run launches its own worker and releases it before returning to the menu. The original 0.2 full comparison is preserved in the preceding repository revision. The launcher warns below the recommended startup memory (16.5 GiB short/parity, 17 GiB for longer cases), with explicit opt-in to a monitored trial. Aim for at least 17 GiB if possible. Do not terminate unrelated processes or change WSL/Docker from this kit.

```powershell
python run.py --mode probe --archive "C:\path\llama-b13604-bin-win-cpu-x64.zip"
python run.py --mode short --archive "C:\path\llama-b13604-bin-win-cpu-x64.zip" --model "C:\path\Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf"
python run.py --mode medium --archive "C:\path\llama-b13604-bin-win-cpu-x64.zip" --model "C:\path\Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf"
python test_probe.py
```

Other diagnostic settings unchanged: 8 CPU threads, mmap, no repack, F16 K/V, SWA full off, no GPU/op/KV offload, Flash Attention **off** to expose softmax. The smaller microbatch and lack of FA make timing non-comparable to the serving engine. Synthetic Japanese input is token-level concatenation, not a serving chat template. 320/2000 use the same template; 4000 uses another. No continuation generation in 0.2.1; no additional observations before the first completes.

## Metrics

- Actual mask determines visible keys; exclude padding.
- All post-softmax heads of all 52 layers at the last input query. Require completed coverage and valid tensor shape/stride/mask.
- K98/K99 (minimum number of highest-probability keys needed to preserve 98%/99% mass), effective support, exact top-k mass; mask classes all-history/windowed describe observed mask, not architecture labels.
- Compare recent 512 + first 4 + exact cold top-K (32/64/128/256 plus offsets -1..4), only for a fresh unshifted single-sequence history with verified contiguous support. If retained mass >=98% and at most half the keys are kept, mark oracle eligibility. This is an oracle over the full actual weights, not a deployable candidate selector, speed estimate or proof of output precision. A 320-token history cannot save keys when using a 512-token mandatory recent window.
- For 0.2.1, logits replay is optional (C) and not silently claimed for observation-only runs. A successful oracle result still requires actual Q/K/V candidate recall, V-vector errors, fused CPU kernel timings and business accuracy tests before integration.

## Result

`results/<timestamp>/HKV_021_share.zip` includes derived CSV/JSON, the sampled memory timeline, a bounded redacted log tail and run status. Raw logs stay local. No raw probabilities, K/V/Q, generated text, logits or model files are copied. Stopped or errored runs are not complete. If optional parity is interrupted after a completed Attention observation, the JSON separately records completed observation and incomplete parity. Review before sharing. Memory telemetry blanks mean the optional child-statistics API was unavailable; Windows host available memory is required for the safety monitor.

## Validation

Pinned x86-64 layout/offsets were verified against the public C headers in 0.2. The DLL/CPU/ABI probe succeeded on Windows and model prefill reached the capture stage, but the 0.2 run was stopped on RAM pressure before complete observation. The 0.2.1 offline tests validate synthetic probability metrics, mock callback/stride reads, safe archive processing, profile limits and atomic progress checkpointing. Native 0.2.1 model execution and peak memory savings are **not yet verified**. The code is not a new binary or an inference engine change.

Pinned source:
- [llama.h](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/include/llama.h)
- [ggml.h](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/ggml/include/ggml.h)
- [Muse Glimmer graph](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/models/muse-glimmer.cpp)
- [Attention graph](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/llama-graph.cpp)
- [Scheduler API](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/ggml/include/ggml-backend.h)

No upstream submission implied.
