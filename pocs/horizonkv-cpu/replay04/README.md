# HorizonKV CPU 0.4 | Replay of saved attention tensors

This experiment reads the six local snapshots captured by [0.3](../replay/). It compares dense GQA and two value-pruning policies against both old kernels. It never loads a model or modifies the llama.cpp inference graph. It runs on one x86-64 CPU thread in the existing Ubuntu-24.04 WSL distribution. No network access, package installation, or Docker commands are required during a run.

## Running

The packaged Windows kit includes the compiled Linux program, object file, GCC/glibc notices and SHA-256 checks. For a source checkout, first run the Linux build below in this directory.

1. Keep the old local_replay/layer-*.hkv files and the observation.json in their parent directory. The share ZIP from 0.3 contains no activations.
2. Use RUN_K16.cmd with Windows x64 Python 3.10+ and the standard WSL drive mount. Select 1 to find the latest complete A2000 run under the old kit in Downloads or a sibling directory. Select 2 to choose a specific run, including an optional B4000. Select S for synthetic replay or T for the executable self-test.
3. The kit checks shape, size and a fingerprint before and after replay. Old files are read-only inputs. All results go to a new timestamped subdirectory. The host RAM stop threshold is 4 GiB and the Linux MemAvailable threshold is 1 GiB. Sampling is advisory and cannot prevent every transient dip. WSL can start if needed. The wrapper copies the benchmark to a private temporary directory, checks its digest again, and cleans up.
4. Read summary.md. The share archive contains only validated numeric results with fixed method names, aggregate reports and a status record with an input fingerprint. The stderr log and raw tensors stay local. Stopped or failed runs share status only. The auto-selector needs the original run folder with all six files.

## Why compare six methods?

- dense03 reproduces the 0.3 allocating FP32 reference with double softmax and its original dot reduction.
- guard03 repeats the 0.3 integer filter with its original conservative screening and full fallback. Its one-off index build is measured separately. The report also charges that entire cost to a single query for context. The original per-head timing order and sample count have been changed for the paired experiment.
- dense1 and dense4 implement full attention with preallocated scratch and FP32 softmax using a double sum. dense1 processes a single query head per tile. dense4 processes four consecutive heads in a common KV group, sharing K and V loads. For these two paths, only the tile width changes. Both retain every valid key.
- strict4 and adaptive4 use exactly the dense4 QK and softmax stages. They select V rows by their newly computed probabilities. strict4 drops rows below 0.005/N, adaptive4 below 0.10/N. Both sum the discarded mass and revert to all V rows if this exceeds 0.015, if no rows remain or if more than 70% of rows would remain. The existing QK and softmax values are reused on fallback. Accepted rows are re-normalized, with no rank sort or persistent index. Mixed tiles may lose some V reuse. Selection uses valid compacted positions, including windowed layers, without assuming slot chronology. There is no causal mask reconstruction and no change to weights.

This is an experimental departure from the original K-selection strategy. It evaluates the benefit of grouping and reducing V work separately. A 4-head group is a computation tile within a group of 16 query heads per KV head. No timing path consults the stored graph outputs or probabilities. Those arrays are references for offline validation.

## Validation and decisions

The captured graph probability and pre-gate output are checked at each head. Full methods require probability L1 <= 0.02, relative output L2 <= 0.02 and cosine >= 0.999. Approximate paths require actual retained graph mass >= 0.98 (1e-6 numerical tolerance), relative L2 <= 0.05 and cosine >= 0.999. For V policies the L1 diagnostic uses probabilities before dropping V rows. For guard03 it refers to dense03. The legacy bound screens selection at runtime, but this report evaluates actual selected mass and output quality. The reference data is used only after the timed calls. Mass alone does not protect against cancellation. There is no automatic model integration.

One warm-up per method is followed by 12 rotating-order rounds per layer. Each timed block includes all 32 heads. Separate profiling runs (five per layer) measure stage costs including ranking and fallback. Whole-layer phase and time fields are repeated on each per-head CSV row for convenience. Count them only once per method/layer. Each round's times are summed over layers and the median over 12 rounds is reported. Timing excludes capture, file I/O, process startup, graph checks and the legacy one-off index. Hot-cache packed F32 replay differs from native F16 K/V or fused Flash Attention. Comparisons are valid within this benchmark only.

- dense1 compares with dense03. dense4 compares with dense1 to isolate grouping. Both also report the ratio to dense03 in JSON.
- Each V policy compares with the fastest dense method passing all checks. The LAB_CANDIDATE screen requires every head to pass, at least one reduced head where applicable, at least 1.10x on median time and 9 wins in 12 paired rounds. These are engineering thresholds chosen for screening, not confidence intervals or production requirements. An individual layer is reported separately. Never select or fit per-layer policies on these same test cases.
- Synthetic runs are always labeled SYNTHETIC. Error statuses and failed layer/head pairs appear in summary.json. Results refer to the last input query of one synthetic message per run. This experiment cannot establish model throughput, prefill latency, or mail accuracy. Only a candidate that transfers to diverse prompts and a native baseline is worth further integration.

## Development

On Linux x86-64 with GCC, AVX2 and FMA:

```bash
bash build_linux.sh
python3 -m unittest -v test_launcher test_report
./bench-linux-x64 --synthetic > /tmp/hkv04-synthetic.csv
```

The build creates a standalone executable, object and checksum. The Linux host must have the C++ static libraries for this build. The packaged kit requires no compiler. C++ tests check fallback, masking-independent selection, AVX2 arithmetic and invalid reference behavior. Python tests include an analytic six-layer fixture, malformed file rejection, paired timing aggregation, local-only sharing and the Linux wrapper. Windows/WSL launch and device results require a device-side run. Keep all local_replay and results directories out of version control.
