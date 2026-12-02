# Reproducing Benchmarks & Accuracy Parity

## 1. End-to-End 5-Workload Latency & Throughput

With `embeddinggemma2-jetha` running on port `42666`:

```bash
python3 benchmarks/bench_eg2.py --url http://127.0.0.1:42666 --iters 7
```

## 2. Per-Op GPU Profiling (`GGML_VK_PERF_LOGGER=1`)

Launch the server with `GGML_VK_PERF_LOGGER=1` to print per-op Vulkan GPU timestamps (ms and TFLOP/s for every `MUL_MAT`, `FLASH_ATTN_EXT`, `RMS_NORM`, and `CLAMP` dispatch):

```bash
VK_ICD_FILENAMES=/path/to/mesa-radv/build/src/amd/vulkan/radeon_devenv_icd.x86_64.json \
ACO_MADMIX_FORCE=1 \
GGML_VK_GCN_MMQ_BS256=1 \
GGML_VK_PERF_LOGGER=1 \
./build-vulkan/bin/embeddinggemma2-jetha --bind 127.0.0.1 --port 42667 --backend vulkan \
  --model model/embeddinggemma-2-Q8_0.gguf \
  --mmproj model/mmproj-embeddinggemma-2-Q8_0.gguf
```

*(Remember to unset `GGML_VK_PERF_LOGGER` for clean unprofiled latency measurements — per-op Vulkan timestamp queries add ~7–10 ms of host synchronization overhead per request.)*

## 3. 5-Modality Cosine Parity Gate (`journey2.py`)

Against a CPU reference server (`--backend cpu` on `:42666`) and the Vulkan server on `:42667`:

```bash
python3 examples/journey2.py \
  --url http://127.0.0.1:42667 \
  --compare-url http://127.0.0.1:42666 \
  --check-prefixes
```

Verified R15 cosine similarities across all 5 modalities & 128/256/512/768 MRL prefixes:
- `text`: **`0.999756`**
- `image`: **`0.999885`**
- `audio`: **`0.999631`**
- `video`: **`0.999833`**
- `mixed`: **`0.999810`**
