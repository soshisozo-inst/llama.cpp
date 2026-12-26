# HorizonKV-inspired CPU attention PoC

Experimental, standalone synthetic attention benchmark. Does not change llama.cpp inference. No model download, no GPU, no disk offload, no KV quantization. One FP32 KV group (head dimension 128), 16 queries, block size 16, recent 512, cold top-K 32 plus neighbors. Compare full attention, exact cold top-K, approximate DC-Box cold top-K and a conservative full-attention fallback. Report timings, selected mass, top-K recall, attention vector errors and fallback rate on diffuse and planted-key synthetic cases. Timings are single-threaded and are not model tokens/s.

Inspired by [HorizonKV (MIT)](https://github.com/ashhart/HKV), v0.2.0. Independent code; no claim of full HKV parity. The approximate selection and floating-point mass guard are not exact model equivalence or product safety guarantees.

Build with `bash build_linux.sh` (x86-64 GCC, AVX2/FMA), then `./bench-linux-x64 --self-test` and `./bench-linux-x64 0 5`. On Windows, use `build_windows.cmd` from an existing x64 MSVC or MinGW developer command prompt. Run `bench-windows-x64.exe --self-test` and `bench-windows-x64.exe 0 5`. The Windows build has not been tested.

The proposed next step is a real-tensor microbenchmark from synthetic prompts, preserving full-attention and sliding-window behavior while validating numerical errors. Only after a beneficial result should a disabled-by-default integration be considered. No upstream submission implied.
