# HorizonKV CPU 0.5 | One-query ggml comparison

This standalone experiment tests whether sharing K/V across query heads still helps against ggml CPU kernels. It reuses six snapshots from the [0.3 capture](../replay/) and follows the [0.4 packed FP32 comparison](../replay04/). All four paths use every visible key. There is no routing, pruning, index construction, model loading, or change to normal inference.

## Running the packaged kit

Keep Windows x64 Python 3.10+, WSL2 Ubuntu-24.04 with the default Windows drive mount, and an AVX2/FMA/F16C CPU. The package includes a statically linked Linux executable. No compiler, downloads or Docker changes are required to run it. The wrapper can start the WSL distribution.

1. Extract into a new directory on a local Windows drive. Keep the original 0.3 run with its observation.json and local_replay/layer-*.hkv files. Shared result archives omit those activations.
2. Open RUN_K16.cmd and select 1 to locate the latest complete A2000 under the old kit in Downloads or an adjacent directory. Select 2 to choose a run explicitly. An existing B4000 is optional. S produces a synthetic comparison. T checks all methods against deterministic double-precision reference calculations.
3. Review the console or summary.md. Each run has its own results directory. The shareable HKV_05_share.zip contains status.json and, on complete comparisons, bench.csv, summary.md and summary.json. It includes numeric metrics, input and executable checksums, and excludes paths, stderr, raw activations, the observation file and model data. No data is uploaded automatically.

The launcher checks capture completion, layout, file sizes and fingerprints. The wrapper verifies the binary digest again after copying it into a private temporary directory. Memory sampling requests a stop below 4 GiB available on Windows or 1 GiB MemAvailable in Linux. Sampling cannot prevent transient dips. Ctrl+C requests a stop. The wrapper limits the benchmark to about five minutes. No global shutdown command is used.

## What is measured

The C++ program links the CPU code from [llama.cpp b13604, eab7ba7ff](https://github.com/ggml-org/llama.cpp/tree/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/ggml). Each method runs as its own ggml graph. Graphs represent only the attention math for the last input position of one prompt, at layers 0, 1, 3, 24, 25 and 51. The 0.3 capture has already applied a shared binary visibility mask by compacting valid K and V rows. It rejects unsupported bias, sinks and scaling. No mask, padding, RoPE, projection, gate or cache update is timed. Shapes use ggml dimension order below.

- **ggml** uses two ggml_mul_mat operations with ggml_soft_max_ext between them. Q is F32 [D,1,32,1], K is F16 [D,N,2,1], and V is pretransposed F16 [N,Dv,2,1]. The KQ precision hint matches [llama-graph.cpp](https://github.com/ggml-org/llama.cpp/blob/eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d/src/llama-graph.cpp). The BF16 hint alone does not establish BF16 arithmetic.
- **flash** uses ggml_flash_attn_ext with the F32 accumulation hint and V in F16 [Dv,N,2,1]. The CPU implementation chooses its own split-KV path for eligible inputs. Timings exclude changing cache layout.
- **reshape** views KQ as [N,32] for row-parallel softmax, restoring [N,1,32,1] before the V product. The original single-query second axis has one row. This view is valid here because visibility is shared and inputs are compacted, with no head-dependent masks or bias.
- **dense4** uses ggml_custom_4d and the same K/V layout as flash. Eight disjoint four-head tiles share loads within each 16-head GQA group. AVX2, F16C and FMA operate on F16 K/V with FP32 query and output. All heads retain their probabilities for validation. Each worker receives tiles by striding over the worker count. Six workers can have uneven loads across eight tiles.

One persistent ggml thread pool per thread count is shared by the four graphs. The tests run sequentially at 1, min(4, limit), and limit threads, deduplicated. The limit is at most 6 and respects available CPUs. No worker pinning is requested. Timing covers ggml_graph_compute only. Graph construction, planning, allocation, packing, validation, file reads and process startup are excluded. The CSV work_bytes field counts plan workspace and any separate probability scratch owned by the custom kernel. It excludes graph tensors, other allocations and process overhead, so it cannot be used to compare total RAM.

Each graph has one warmup and 12 timed calls per layer. Four balanced execution orders rotate by round and layer. Each call includes all 32 query heads. Per-round totals are sums over layers at the same round index, computed after independent layer loops. The reported median is a replay statistic. It is not a measurement of a sequential model pass. The same input is repeatedly reused with warm caches. Cross-thread comparisons are descriptive and can reflect system load.

## Reading the screen

- Every call including warmup is compared with the saved pre-gate output, or with an independent FP64 calculation in synthetic mode. Thresholds per head are relative L2 at most 0.02, cosine at least 0.999, and, when available, probability L1 at most 0.02 against normalized reference weights. Flash does not expose probability rows. Its L1 is recorded as -1 in CSV and null in JSON. Any error over threshold counts the head as failed once. The maximum absolute F16 round-trip error for K/V must be zero for promotion.
- Within each thread count the faster passing stock control is the timing reference. Candidate speedup equals control median divided by candidate median. LAB_CANDIDATE requires both controls and the candidate to pass, at least 1.10x speedup, and a shorter layer sum in at least 9 of 12 paired rounds. These are exploratory engineering thresholds. Synthetic mode never promotes a candidate. A COMPLETE run may have zero successful candidates.
- A promising result warrants an independent repeat, additional positions and prompts, and a Windows-native comparison including the real cache layout. Changes to production would require logit and task regression tests, whole-model prefill, decode, memory, queue and latency measurements. No token rate or mail accuracy follows from this test.

## Rebuilding from source

Use Linux x86-64 with GCC and G++ supporting C++17, static runtime libraries, GNU core utilities and Python 3.10+. From this directory on the experiment branch, run:

```bash
bash build_linux.sh
python3 -B -m unittest discover -v
```

When using the extracted package, supply the root of a checkout of the pinned llama.cpp revision as the first argument to build_linux.sh. The script checks the ggml source manifest and builds a CPU-only subset with pthreads and no OpenMP, BLAS or GPU backend. This standalone Linux build differs from the packaged Windows DLL. The ZIP includes the combined object for relinking, the MIT notice for ggml, and runtime notices. To relink the supplied object and verify the program:

```bash
g++ -static -Wl,--gc-sections bench-linux-x64.o -pthread -lm -ldl -o bench-linux-x64
./bench-linux-x64 --self-test
sha256sum bench-linux-x64 > bench-linux-x64.sha256
```

Integration tests use a six-layer analytical fixture with distinct head patterns. They invoke the Linux program through the wrapper and simulate the Windows process boundary and host RAM reading. No snapshots or device results belong in version control.
