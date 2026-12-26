# HorizonKV CPU 0.3 — real Q/K/V replay and AVX2 candidate filter

**Experimental replay only**, not an inference engine modification or a serving-speed benchmark. The previous probability-only diagnostic can tell whether sparse selection could work with oracle information; this adds a real, non-oracle selector and value-vector checks.

## Workflow

On Windows x64, with the existing pinned b13604 CPU ZIP and Muse Glimmer 1.5 30B UD-IQ3_M GGUF, use RUN_K16.cmd. The pinned release ABI, hashes, model layout, mmap/no repack, 8 threads, batch/ubatch 64/32 and F16 K/V remain unchanged. Flash Attention remains disabled for capture. The worker observes the final single input query, captures six predetermined layers (0, 1, 3, 24, 25, 51), and verifies complete softmax coverage across all 52 layers. Q, K, V, probability and output snapshots are stored on disk locally, one layer at a time. Raw snapshots only contain activations for the supplied synthetic Japanese prompt, not real mail. They are never included in the share archive or pushed to GitHub. They can be deleted after replay.

The Windows worker exits and releases the model before the launcher calls Ubuntu-24.04 in WSL2 to run the standalone C++ benchmark on the captured tensors. It uses one CPU thread. No package installation, internet, GPU, Docker command, configuration changes or background inference service. The supplied static executable needs AVX2 and FMA. The launcher checks 4 GiB host free RAM during capture and replay; the WSL script also checks at least 1 GiB Linux MemAvailable and has a timeout/stop-file mechanism. These are sampled safety monitors, not hard guarantees.

Menu:
- **1**: 2,000-token capture then replay (recommended initial real-model measurement).
- **2**: 4,000-token capture then replay; different synthetic text, windowed layers recorded but deliberately not sparsified if ordered full history cannot be established.
- **C**: 320-token observed/unobserved logits parity (0.2.1 procedure).
- **S**: synthetic-only replay, no model. Useful to check WSL launch.
- **R**: repeat replay on latest complete local capture, no model.
- **M/P/T/0**: memory, runtime probe, offline Python tests, quit.

Start with 1, share the generated HKV_03_share.zip even if STOP/ERROR. If only replay fails, run R after correcting the stated issue; local tensor files remain available. Use M if memory is tight; 17 GiB host available recommended for real capture. Do not lower the 4 GiB stop threshold. C tests the original observation callback, not the added QKV capture, and does not prove output equivalence for an integrated sparse kernel.

## Captured graph tensors

Pinned graph (b13604, eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d):
- At kq-N, use actual mul_mat operands K[d,slot,kv_head,1] and Q[d,1,query_head,1].
- At kq_soft_max-N, verify binary mask, scale and no bias/sinks/transform, then retain valid keys only, exact reference probabilities and their order.
- At kqv-N, obtain V[slot,dv,kv_head,1] and graph output[dv,1,query_head,1]. Access by verified byte strides, float16 or float32; no mutable tensor access.
- Reject unexpected names, dtypes, layouts, scales, missing layers. Replay only after complete capture. A dense reimplementation must match the actual graph probabilities and value output, otherwise the experiment is REF_MISMATCH. BF16/F16 engine-specific dot/rounding may cause mismatch; that is a diagnostic failure, not grounds to loosen thresholds without analysis.

The six chosen layers are fixed independently of their observed sparsity; they are not a statistically representative sample of all layers or generation steps. GQA maps 16 Q heads per each KV head. The compact quantized key index is shared among their Q heads, but the replay kernel does not yet fuse multiple heads or use an incrementally updated production index.

## Candidate algorithm

1. Dense baseline: packed FP32 exact dot, AVX2 FMA, stable softmax, weighted sum. Reference checks compare both probabilities and output against the captured graph.
2. Build per-K 7-bit symmetric quantization (range -63..63), with scale, integer sum, L2 norms and residual. Quantize Q for each head. AVX2 unsigned×signed integer multiply-add with shifted query (range 1..127) avoids 16-bit saturation; subtract 64×sum(K).
3. Rank cold keys by approximate scores, with no reference probabilities exposed to the selector. Keep first 4 and most recent 512 plus up to 256 cold keys, total at most half of visible keys. Exact scores and exact V aggregation for selected keys.
4. Estimate retained-mass lower bound using Cauchy–Schwarz quantization residual upper scores for omitted keys and a conservative floating-point allowance. If bound <0.98, run the full packed-F32 baseline. Non-ordered/windowed positions fall back without treating physical slot order as chronological. This bound is an engineering check against the packed-F32 score model; it is not formally certified against all floating-point behavior or arbitrary graph precision. Even a mass bound is not an output-vector or task-accuracy guarantee.

## Measurement and lab gate

For each head, test dense reference, candidate, and guarded (including fallback work). Take median of five runs per head and sum across heads; index build separately recorded once per layer, so reported speed ratios exclude index creation, raw capture, transpose, WSL launch and model inference. Dense baseline uses packed FP32, not optimized llama.cpp native F16/FA. No end-to-end speed claim. Cold-budget and filter thresholds are fixed before the real trials.

- Ref check: probability L1 <= .02 AND output relative L2 <= .02.
- Guard check: observed retained mass >= .98; output relative L2 <= .05; cosine >= .999; numerical bound not over observed mass by > .002.
- LAB_CANDIDATE only when every head passes reference/guard, at least one head accepted sparse selection without fallback, and guarded speedup >=1.10. This is a screening threshold, not a product gate. Index build/update and dense native comparisons remain required.
- Synthetic data returns NO_PASS by design; useful for mechanical validation only.
- Share CSV contains per-head derived values and summary JSON. No Q/K/V, exact probability rows, output vectors or raw engine logs are shared. The local replay file has explicit bounds and shape checks.

## Build / development validation

Linux x64 GCC, AVX2/FMA:
```bash
bash build_linux.sh
./bench-linux-x64 --self-test
./bench-linux-x64 --synthetic
python3 -m unittest -v test_probe test_capture
```

The provided executable was built in a Linux development environment (not K16). Tests cover ABI and masked metrics, stride-aware mock tensor capture, capture format readback into the C++ kernel, malformed graph rejection, local-only sharing, AVX2 dot, planted/diffuse guard and pipeline status. Synthetic concentrated distributions can pass the mass check while diffuse distributions fall back. This does not establish a speedup. Actual Windows QKV capture, K16 timing, and model-integration parity remain unverified until the next device run.

Source references:
- [Muse graph](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/models/muse-glimmer.cpp)
- [Attention graph](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/llama-graph.cpp)
- [ggml matmul and softmax](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/ggml/src/ggml.c)

The benchmark is not linked into llama.cpp. Do not deploy approximate inference based on these results.
