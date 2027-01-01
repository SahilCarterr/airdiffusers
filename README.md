<p align="center">
  <img src="https://raw.githubusercontent.com/SahilCarterr/airdiffusers/main/assets/airdiffusers.png" width="156" alt="AirDiffusers rocket lifting off from a golden cloud">
</p>
<h1 align="center">AirDiffusers</h1>
<p align="center"><strong>Generate MiniMax H3 images and videos and MAGI-2 videos with limited GPU memory.</strong></p>
<p align="center">
  <a href="https://pypi.org/project/airdiffusers/"><img src="https://img.shields.io/pypi/v/airdiffusers" alt="PyPI version"></a>
  <img src="https://img.shields.io/pypi/pyversions/airdiffusers" alt="Supported Python versions">
</p>
<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#minimax-h3-video">MiniMax H3 video</a> ·
  <a href="#magi-2-video">MAGI-2 video</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#python">Python</a> ·
  <a href="#full-checkpoint-benchmark">T4 benchmark</a> ·
  <a href="#memory-and-speed">Memory tuning</a> ·
  <a href="https://huggingface.co/MiniMaxAI/MiniMax-H3-Image">Model</a>
</p>

AirDiffusers loads one transformer block at a time from disk and releases its weights after use. This lets you run [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) without holding the full checkpoint in GPU or system memory.

## Quickstart

Use Python 3.11 or newer. Install the [PyPI package](https://pypi.org/project/airdiffusers/) with the dependencies for your model. Video generation requires Linux, Git and a CUDA build of PyTorch.

| Task | Install | Model options |
| --- | --- | --- |
| [MiniMax H3 Image](#minimax-h3-image-q8_0) | `python -m pip install -U airdiffusers` | Full checkpoint, Q8_0 or UD-Q4_K_XL |
| [MiniMax H3 video](#minimax-h3-video) | `python -m pip install -U "airdiffusers[h3video]"` | INT8 with Turbo LoRA and CrispVAE, or full BF16 |
| [MAGI-2 video](#magi-2-video) | `python -m pip install -U "airdiffusers[magi2]"` | QTIP 2-bit or ternary experts with W6A8, optional DMD2 LoRA |

**New in 0.4.0** — MiniMax H3 video can resume from per-step checkpoints. The [BF16 pipeline](#full-bf16-video-with-optional-sparse-attention) also supports experimental Triton sparse attention. MAGI-2 adds [ternary experts](#ternary-16-bit-experts-with-w6a8).

The examples below use `AirPipeline.from_pretrained`. The first call downloads the selected weights. For the image CLI, run `python -m airdiffusers --help`.

## MiniMax H3 Image Q8_0

[Run the fox example in Colab](https://colab.research.google.com/github/SahilCarterr/airdiffusers/blob/main/examples/fox.ipynb) or use the following Python code. Use a GPU runtime and allow at least 50 GB of free SSD space after installing Python dependencies.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "unsloth/MiniMax-H3-Image-GGUF",
    quantization="Q8_0",
    low_memory=True,
)
result = pipe(
    "A red fox sitting in a snowy pine forest at sunrise, realistic wildlife photograph, soft golden light, fine fur detail",
    seed=42, width=2048, height=2048, log_path="fox.log",
)
image = result.images[0]
image.save("fox.png")
print(f"Generated in {result.seconds:.1f} seconds")
```

The first call to `from_pretrained` downloads a pinned [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1352-400a530) archive from GitHub, checks its SHA-256 digest and starts the bundled `sd-cli` to check compatibility. The engine is cached under `~/.cache/airdiffusers` (or `$XDG_CACHE_HOME/airdiffusers`). The CUDA archive is about 1.1 GB. Automatic builds cover Linux x86-64 (Ubuntu 24.04 builds, CUDA 12 when `nvidia-smi -L` reports a GPU, otherwise CPU) and Apple Silicon macOS. On other platforms or to use your own H3-capable build, pass `sd_cli` as the executable path or command name.

The [Q8_0 transformer](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF) (22.03 GB), Q4_K_M Qwen3-VL text encoder (18.22 GB) and original VAE (2.34 GB) download into the Hugging Face cache. Use `cache_dir` to choose another model directory. After setup, use `local_files_only=True` or `--offline` to require cached files. The GGUF engine manages its own weights. Diffusers prefetch, compression and attention flags do not apply.

For the faster Q8_0 profile on a GPU with more memory, omit `low_memory=True` or run the CLI with explicit budgets.

```sh
python -m airdiffusers 'A red fox in a snowy forest' --backend gguf \
  --max-vram 12 --max-ram 6 --output fox-q8.png --log-path sd.log
```

The optional budgets are GiB values for managed buffers. Total RSS and device usage can exceed them. Each call starts a new process. Timings include model loading, sampling, VAE decoding and writing the intermediate PNG. They exclude downloading. Generation uses CPU RNG, six Euler steps, H3 image sigmas and guidance scale 1.0. Matching seeds across engines does not guarantee matching initial noise.

For local files pass `--model /path/to/folder` or supply the folder as the first argument of `GGUFPipeline.from_pretrained`. Use the following layout.

```text
minimax_h3_image_pruned-Q8_0.gguf
qwen3vl_32b_minimax_h3-Q4_K_M.gguf
vae/diffusion_pytorch_model.safetensors
```

### MiniMax H3 Image UD-Q4_K_XL

Select [Unsloth's 13.61 GB transformer](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/blob/main/minimax_h3_image_pruned-UD-Q4_K_XL.gguf) by name. This replaces only the 22.03 GB Q8_0 file. The same Q4_K_M text encoder and VAE bring the total to 34.16 GB. Existing cached components are reused. For a local folder, replace the first file above with `minimax_h3_image_pruned-UD-Q4_K_XL.gguf`.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "unsloth/MiniMax-H3-Image-GGUF",
    quantization="UD-Q4_K_XL",
    low_memory=True,
)
result = pipe("A red fox in a snowy forest", seed=42, log_path="q4.log")
result.images[0].save("fox-q4.png")
```

```sh
python -m airdiffusers 'A red fox in a snowy forest' --backend gguf \
  --quantization UD-Q4_K_XL --low-memory --output fox-q4.png --log-path q4.log
```

Omit `quantization` to keep the GGUF default of Q8_0. The transformer is already quantized. `low_memory=True` separately limits the buffers used while streaming it.

### Lower GGUF memory use

Use `--low-memory` on a machine with limited RAM or VRAM. It trades extra SSD reads for a smaller working set. The checkpoint files, precision, six-step schedule and output dimensions stay the same.

```sh
python -m airdiffusers 'A red fox in a snowy forest' --backend gguf --low-memory \
  --width 2048 --height 2048 --seed 42 \
  --output fox-low.png --log-path low.log
```

In Python, pass `low_memory=True` to `GGUFPipeline.from_pretrained`. For benchmarking, replace both explicit budget flags in the command below with `--low-memory`. Add `--quantization UD-Q4_K_XL` to benchmark Q4. The Q4 output is named `fox-ud-q4_k_xl.png`.

The preset reads weights from disk as needed, forces segmented execution where supported, and groups H3 attention heads with a 32 MiB query/key budget. Each head keeps access to the full token sequence. The GGUF path also avoids importing PyTorch at launch. The Q8_0 preset targets 2.5 GiB of GPU buffers and 0.5 GiB of host weight buffers. UD-Q4_K_XL targets 1.5 GiB and 0.25 GiB respectively. Override either target with `--max-vram` or `--max-ram`. Allow additional space for activations, work buffers, the CUDA runtime and the operating system.

For measurements on a single NVIDIA GPU under Linux, install `nvidia-ml-py psutil` and run the benchmark from the repository root. Its logs include the prompt. The comparison script requires `scikit-image lpips` and downloads AlexNet weights on first use. Supply `--alex-weights` with zip-format LPIPS v0.1 AlexNet linear weights if PyTorch rejects the package's legacy weight file.

```sh
python -m scripts.benchmark_gguf 'A red fox in a snowy forest' \
  --results ./run \
  --max-vram 12 --max-ram 6 --size 2048 --seed 42
python -m scripts.compare_images fox.png ./run/fox-q8.png
```

### Reuse a Q4 prompt across seeds

For several variations of a text prompt, enable `cache_prompt=True` and keep the same pipeline instance. This uses the bundled stable-diffusion.cpp DGL interface. It requires `quantization="UD-Q4_K_XL"` and `low_memory=True` and supports both memory budgets above.

```python
from airdiffusers import AirPipeline

with AirPipeline.from_pretrained(
    "unsloth/MiniMax-H3-Image-GGUF",
    quantization="UD-Q4_K_XL",
    low_memory=True,
    cache_prompt=True,
) as pipe:
    for seed in (42, 43):
        result = pipe("A red fox in a snowy forest", seed=seed, log_path=f"fox-{seed}.log")
        result.images[0].save(f"fox-{seed}.png")
        print(seed, result.prompt_cache_hit, result.seconds)
```

The first generation encodes the prompt. The pipeline retains the latest text prompt and two small conditioning tensors in memory. A new seed reuses the tensors while regenerating the noise, all six Euler steps and the final image. Changing the prompt, dimensions or encoder file metadata triggers a new encoding. Image edits bypass this cache. Clear it with `pipe.clear_prompt_cache()` or exit the context manager. Separate CLI calls do not share the cache.

To measure a repeat, add `--cache-prompt` to the Q4 low-memory benchmark command. This runs two full generations with the same seed. Compare `first.png` with `fox-ud-q4_k_xl.png` for correctness. The usage CSV covers the repeat only.

In one Colab T4 test with the default Q4 memory budgets, the 2048 × 2048 fox took 322.68 seconds on the first call and 235.16 seconds on the repeat. Both PNGs matched the earlier seed-42 baseline byte for byte. The repeat skipped 70.26 seconds of encoding. Sampling also varied from 205.37 to 189.17 seconds. The repeat peaked at 2.17 GiB of device-wide VRAM and 0.93 GiB of combined Python and engine RSS sampled every 250 ms, excluding OS file cache. A new prompt still incurs encoding.

### Linux GGUF file cache reuse

With `low_memory=True`, both Q8_0 and UD-Q4_K_XL on Linux reuse file cache pages between denoising steps. It checks which weight blocks are already resident with `mincore` and uses `sendfile` to mark a subset as recently used. The OS can reclaim these pages. They consume system memory outside process RSS and compete with other cached files. No weights are requantized.

The helper skips files owned by another user, machines reporting under 3 GiB of available memory, and checkpoints that already fit in available memory. Disabling it can help on fast storage or shared hosts. Use `reuse_cache=False` in Python or `--no-reuse-cache` with the CLI or benchmark script.

#### Q8_0 results

On one Colab Tesla T4 with 12 GiB of system memory, we compared two runs of the same 2048 × 2048 fox prompt, seed 42, six Euler steps, CUDA Flash Attention and 32 MiB attention groups. The Q8_0 transformer started with zero resident pages in each run. Both used the same cached checkpoint files, 2.5 GiB GPU and 0.5 GiB host buffer targets. Times include loading and exclude downloads.

| Measurement | Reuse off | Reuse on |
| --- | ---: | ---: |
| Generation | 617.39 s | 474.67 s |
| Denoising | 517.67 s | 374.25 s |
| Storage reads | 144.35 GB | 103.00 GB |
| Peak device-wide VRAM | 3.50 GiB | 3.50 GiB |
| Peak combined process RSS | 1.88 GiB | 1.88 GiB |

The optimized run took 23.1% less time and read 28.6% fewer bytes. Both PNGs matched the previous Q8_0 output byte for byte. The benchmark uses Linux block input counters for Python and the engine during generation. The 250 ms memory samples exclude reclaimable OS file cache from process RSS.

Storage speed and cache state matter. In a separate pair without resetting the transformer cache, the enabled run took 473.23 s and the following disabled run took 463.90 s. The second run could reuse pages already in memory. To disable the helper use `reuse_cache=False` or `--no-reuse-cache`.

#### Q4 results

One run per setting in the same Colab T4 session, 12 GiB system memory, 2048 × 2048 fox, seed 42, six steps, CUDA Flash Attention and the original 32 MiB attention groups. Times exclude downloads. Before measurements came from the earlier runs in this session. Cache state and disk throughput can vary.

| GPU / host targets | Before | With reuse | Time saved | Peak device VRAM | Combined process RSS with reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.5 / 0.5 GiB | 405.45 s | 308.37 s | 23.9% | 3.18 GiB | 1.88 GiB |
| 1.5 / 0.25 GiB (default) | 420.92 s | 313.40 s | 25.5% | 2.17 GiB | 1.87 GiB |

Denoising took 206.55 s and 197.08 s respectively. Both outputs matched the earlier Q4 PNG byte for byte. The lower VRAM setting took about five seconds longer overall.

### UD-Q4_K_XL benchmark without file cache reuse

One run per setting on the same Colab Tesla T4 with the same fox prompt, seed 42, 2048 × 2048 resolution, six Euler steps and stable-diffusion.cpp build 400a530. Times include loading and decoding and exclude downloads.

| Measurement | Q8_0 low memory | UD-Q4_K_XL with Q8 budgets | UD-Q4_K_XL low memory |
| --- | ---: | ---: | ---: |
| GPU / host buffer targets (GiB) | 2.5 / 0.5 | 2.5 / 0.5 | 1.5 / 0.25 |
| Generation | 615.24 s | 405.45 s | 420.92 s |
| Denoising | 516.02 s | 307.13 s | 307.89 s |
| Sampled device-wide VRAM | 3.50 GiB | 3.18 GiB | 2.17 GiB |
| Engine peak RSS | 1.82 GiB | 1.82 GiB | 1.82 GiB |
| Sampled Python + engine RSS | 2.09 GiB | 1.88 GiB | 1.88 GiB |

Both Q4 images had identical SHA-256 hashes. The tighter GPU budget saved about 1 GiB and added 15.5 seconds, mostly during VAE decoding. To reproduce the faster Q4 run in this table, add `reuse_cache=False, max_vram=2.5, max_ram=0.5` to the Q4 example. Peak engine RAM stayed effectively unchanged. Q4 used cached files offline, while Q8 ran after downloading weights in the same process, so the Python RSS difference may reflect setup. Memory samples were taken every 250 ms and can miss brief peaks.

Against the Q8_0 image, Q4 scored 0.9032 RGB SSIM, 0.1216 LPIPS (AlexNet v0.1) and 20.71 dB PSNR. Against sliced BF16 it scored 0.8805, 0.1459 and 19.55 dB respectively. These measure similarity on one prompt.

### Q8_0 benchmark

One 2048 × 2048 fox image per configuration, seed 42, six steps, on separate Colab Tesla T4 sessions. The comparison uses the same prompt and the sliced BF16 image as reference.

| Measurement | Sliced BF16 | Q8_0 GGUF |
| --- | ---: | ---: |
| Elapsed time excluding downloads | 31 min 16 s | 6 min 36 s |
| Six denoising steps | 1,650 s | 302 s |
| Highest sampled device-wide VRAM | 2.68 GiB | 13.01 GiB |
| Host RAM (process RSS) | 3.03 GiB | 9.35 GiB |

The GGUF measurement includes process startup and loading, while BF16 timing begins after pipeline setup. GGUF uses the Q4_K_M text encoder, stable-diffusion.cpp build 400a530, memory mapping and managed budgets of 12 GiB VRAM and 6 GiB host RAM. The engine's high-water RSS was 8.90 GiB. The table shows the highest sampled sum of engine and Python RSS, which can count shared pages twice. BF16 uses single-process peak RSS. Device memory was sampled every 250 ms for GGUF and every 10 seconds for BF16.

At full resolution, RGB SSIM was 0.9457, PSNR was 24.08 dB and LPIPS (AlexNet v0.1) was 0.0659. These describe similarity for one image. The 4.74× elapsed-time ratio combines engine, precision, memory use and storage differences. It does not isolate quantization.

### Q8_0 low-memory results before file cache reuse

Both runs used the same Colab Tesla T4, Q8_0 transformer, Q4_K_M text encoder, VAE, fox prompt, seed 42, six steps and 2048 × 2048 resolution. Each configuration ran once.

| Measurement | Original Q8_0 (12/6 GiB budgets) | Low-memory Q8_0 |
| --- | ---: | ---: |
| Highest sampled device-wide VRAM | 13.01 GiB | 3.50 GiB |
| Highest sampled combined Python and engine RSS | 9.35 GiB | 1.86 GiB |
| Engine peak RSS | 8.90 GiB | 1.82 GiB |
| Denoising | 302 s | 517 s |
| Elapsed time including model load | 6 min 36 s | 10 min 17 s |

The low-memory preset used 73% less sampled VRAM and 80% less sampled process RAM. Extra disk reads increased generation time. The two PNGs differed slightly, with full-resolution RGB SSIM 0.9854, LPIPS (AlexNet v0.1) 0.0176 and PSNR 31.59 dB. Compared with the BF16 reference, the low-memory image scored 0.9460 SSIM and 0.0666 LPIPS.

We sampled VRAM and combined RSS every 250 ms. RSS can include shared pages twice and excludes the OS file cache outside the processes. Measurements may miss brief spikes. Both runs had a 15 GiB GPU available, so these results do not establish minimum hardware requirements.

## Commands

The default Diffusers backend uses the original BF16 checkpoint. Allow 135 GB for the weights plus extra SSD space. For GPU inference use [CUDA-enabled PyTorch and matching torchvision](https://pytorch.org/get-started/locally/).

### Edit the image you just generated

```sh
python -m airdiffusers 'Turn <Picture 1> into a watercolor illustration' \
  --image fox.png --query-chunk-size 128 --output watercolor.png
```

Repeat `--image` for more references. The prompt refers to files in the order you pass them, starting with `<Picture 1>` and `<Picture 2>`.

### Try a smaller canvas

```sh
python -m airdiffusers 'A lighthouse above the sea' \
  --width 1024 --height 1024 --min-generation-area 1048576 \
  --query-chunk-size 128 --seed 7 --output lighthouse.png
```

The default minimum area is 2048 × 2048. Lowering it can reduce activation memory and change image quality. You still need the full checkpoint.

### Reuse cached weights offline

After generating a BF16 image online, run the following command in the same environment with the same cache.

```sh
python -m airdiffusers 'A snowy forest under the northern lights' \
  --offline --query-chunk-size 128 --output aurora.png
```

To store downloads on another drive, pass `--cache-dir /mnt/ssd/hf` on the first run and every subsequent run. For an existing snapshot, use `--model /path/to/snapshot`. If you downloaded a specific revision, include the same `--revision` when running offline.

### Common options

| Option | What it controls |
| --- | --- |
| `--device cuda` | Require CUDA. Use `--device cpu` to select the CPU explicitly. |
| `--query-chunk-size 128` | Process 128 attention query rows at once. Omit for native attention. |
| `--prefetch` | Read the next block on a CPU worker while the current block runs. Off by default. |
| `--seed 42` | Set the random seed. The default is 42. |
| `--output result.png` | Choose where to save the image. Defaults to `output.png`. |

## Python

```python
import torch
from airdiffusers import AirPipeline

with AirPipeline.from_pretrained(
    "MiniMaxAI/MiniMax-H3-Image",
    device="cuda",
    query_chunk_size=128,
    prefetch=True,
) as pipe:
    result = pipe(
        "A red fox in a snowy pine forest at sunrise",
        generator=torch.Generator().manual_seed(42),
        width=2048,
        height=2048,
    )
    result.images[0].save("fox.png")
```

For editing, pass a PIL image or a list of images as `image=`. Reuse the open pipeline for sequential requests. Avoid calling `.to()` on the whole pipeline because AirDiffusers moves individual blocks between devices.

## Full-checkpoint benchmark

<p align="center">
  <img src="https://raw.githubusercontent.com/SahilCarterr/airdiffusers/main/assets/fox.png" width="384" alt="A red fox in a snowy pine forest at sunrise, generated by MiniMax H3">
  <br>
  <em>2048 × 2048 · Tesla T4 · 31 min 16 s · 2.08 GiB peak PyTorch allocation</em>
</p>

With attention sliced into 128 query rows, the T4 produced the same PNG byte for byte as native attention. Peak PyTorch allocation fell from **9.95 to 2.08 GiB**. The highest device-wide sample was **2.68 GiB** with slicing. Both runs used a 15 GiB card.

### Reproduce the fox benchmark

```sh
python -m airdiffusers \
  'A red fox sitting in a snowy pine forest at sunrise, realistic wildlife photograph, soft golden light, fine fur detail' \
  --revision 8ced60068623def5b74b4d10558117cb61d6482d \
  --seed 42 --prefetch --query-chunk-size 128 --output fox-sliced.png
```

For the native attention run, remove `--query-chunk-size 128` and change the output to `fox-native.png`. Both runs used six steps, BF16 transformer blocks, an FP32 VAE, one-block prefetch and no compression. The Colab T4 had 15 GiB of GPU memory and 12.7 GiB of system memory.

| Measurement | Native attention | 128 query rows at a time |
| --- | ---: | ---: |
| Peak PyTorch CUDA allocation | 9.95 GiB | 2.08 GiB |
| Highest sampled device-wide VRAM | 10.66 GiB | 2.68 GiB |
| Peak process RAM (RSS) | 2.92 GiB | 3.03 GiB |
| Generation time after setup | 31 min 45 s | 31 min 16 s |

These are single observations, not minimum hardware requirements. The T4 still had 15 GiB available. Device-wide VRAM was sampled every 10 seconds and can miss brief peaks. Peak allocation comes from PyTorch's allocator. RSS covers the inference process and excludes the separate download. Each run streamed roughly 446 GB of weights, excluding VAE and embedding lookups. The elapsed times exclude the initial 135 GB download. Different resolutions, prompts, reference images and hardware can change the results.

The checkpoint revision was [8ced600](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d). The environment used PyTorch 2.14.1+cu130, Diffusers 0.43.0, Transformers 5.27.1, Accelerate 1.16.0 and Safetensors 0.8.0. To use the measured low-memory configuration, pass both `--prefetch` and `--query-chunk-size 128`. Full-checkpoint editing and compressed inference have not been benchmarked.

## Memory and speed

* The Qwen3-VL text encoder gathers embedding rows on CPU. Only the first 50 decoder layers execute. H3 uses the hidden state before final normalization. The vision branch runs only for edits.
* The denoiser reads the token refiner, transformer blocks and output heads as needed. The upstream modular pipeline handles layout, rotary positions, six sampling steps and the matching head for each step. Each full pass visits approximately 66 GB of weights. A slow disk can make inference take tens of minutes.
* Set `query_chunk_size=128` or `--query-chunk-size 128` to limit the number of query rows computed at once. All keys and values remain visible to every row. This is most useful on GPUs without fused BF16 attention. Omit the option for native Diffusers attention.
* The VAE loads its encoder or decoder for that phase and retains those weights across tiles. It uses H3's default overlapping tiles. Activations, the VAE phase, optional vision encoder and CUDA runtime all contribute to peak memory.
* Start with prefetch disabled. Set `prefetch=True` or `--prefetch` to warm the next block on a CPU worker. `max_prefetch_bytes` skips prefetch for blocks whose uncompressed parameter size exceeds that threshold. It does not cap total RAM or VRAM.
* The default minimum canvas area is 2048 × 2048. For a smaller experimental run, set `--width 1024 --height 1024 --min-generation-area 1048576`. Quality can change. Reducing the canvas saves activation memory while leaving weight traffic similar.
* For an existing snapshot, supply its directory as `--model` or the first argument of `from_pretrained`. It must contain `modular_model_index.json`, `processor/`, `tokenizer/`, `scheduler/`, `text_encoder/`, `transformer_diffusers/` and `vae_diffusers/`. Use `--offline` to disable Hub downloads.

### Experimental disk compression

```sh
python -m airdiffusers 'A lighthouse above the sea' \
  --compression int8 --compression-dir ./h3-int8 \
  --query-chunk-size 128 --output lighthouse-int8.png
```

`int8` and `int4` cache large denoiser matrices as symmetric groups of 128 values with FP32 scales. The first use writes additional files and may be slower. Keep the original checkpoint. The cache reduces subsequent disk traffic, but each block is expanded into its compute dtype before execution. Compression is lossy and may affect image quality. Use a separate cache directory outside the checkpoint. Cache keys use file paths, sizes and modification times. Clear the cache if replacing files while preserving that metadata.

## Tests

From the repository root, install the development copy and run the local tests.

```sh
pip install -e .
python -m unittest discover -s tests -v
```

For an optional GPU run, use `sh scripts/test_colab.sh`. This sends the package and tests to an ephemeral GPU runtime. It tries G4, A100, L4 and finally T4 on allocation failure and consumes Colab quota. Tests use miniature random models and synthetic tokenization. They compare text-to-image and reference editing against the in-memory Diffusers pipeline, exercise exception cleanup and verify the compressed cache separately. They do not download full weights.

Use `python -m scripts.benchmark_block /path/to/snapshot` to compare peak CUDA allocations for the first real denoising block with and without query slicing. This microbenchmark uses synthetic activations at 4,128 tokens and needs enough VRAM for the larger unsliced case.

## Attribution and model terms

AirDiffusers adapts layer hooks, prefetching and memory-mapped embeddings from [AirLLM](https://github.com/lyogavin/airllm). See [NOTICE](https://github.com/SahilCarterr/airdiffusers/blob/main/NOTICE) and [the Apache 2.0 license](https://github.com/SahilCarterr/airdiffusers/blob/main/LICENSE) for AirLLM code attribution. Model weights are downloaded separately and use the [MiniMax H3 Image community license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE).


## MiniMax H3 video

Install the video extra on Linux with Git and CUDA PyTorch. Start with the compressed pipeline below or select [full BF16](#full-bf16-video-with-optional-sparse-attention).

```bash
python -m pip install --upgrade "airdiffusers[h3video]"
```

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "MiniMaxAI/MiniMax-H3",
    quantization="int8",
    cache_dir="./h3-cache",
)
path = pipe.generate(
    "An adult swordswoman parries a robot's punch with a glowing green sword. "
    "She leaps over its shoulder as sparks rain down on an empty city avenue.",
    width=640,
    height=352,
    duration=15,
    seed=42,
    context_frames=124,
    checkpoint_dir="./action-steps",
    output="action.mp4",
)
print(path)
```

With `checkpoint_dir`, each completed model prediction is saved atomically in its own safetensors file. To resume, run the same call again with the same prompt, seed, dimensions, duration, context settings and model. Keep **all** consecutive files from `step-1.safetensors` through the latest step. The deterministic sampler replays these predictions to rebuild its history and only calls the video model for missing steps. Prompt encoding and model loading still run. Use a fresh directory for a different request. An interruption during a step loses that step's unfinished work.

Colab's local disk is temporary. Copy the files off the VM as they appear and restore them to the checkpoint directory on a new VM before restarting.

This text-to-video path downloads about 41 GB of weights on first use. Allow extra space for dependencies and temporary files. AirDiffusers loads the NVFP4 Qwen3-VL text encoder, pruned INT8 ConvRot FL2VA model with a four-step Turbo LoRA, audio VAE and INT8 CrispVAE in stages. The runtime can expand compressed weights depending on GPU support. It runs pinned checkouts of [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [the CrispVAE loader](https://github.com/dheeai/ComfyUI-H3-CrispVAE) in a subprocess without starting a web server.

Use multiples of 32 for width and height and 1–15 whole seconds. The MP4 contains 24 frames per second with audio. Extra frames required by H3 are trimmed. Overlapping context windows reduce attention memory and may affect motion continuity. Omit `context_frames` to sample the full sequence together. Pass `save_latents="action.safetensors"` to save the final video and audio latents before decoding.

Review the terms for [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [compressed weights and Turbo LoRA](https://huggingface.co/Comfy-Org/MiniMax-H3), and [CrispVAE](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE). CrispVAE decodes H3 video latents. It cannot generate a video on its own.

### Full BF16 video with optional sparse attention

Use the same `airdiffusers[h3video]` installation. Sparse attention requires Triton compatible with your CUDA PyTorch build. The unpruned model downloads about 115 GiB of weights and uses 20 steps with the original video and audio decoders. No Turbo LoRA is applied.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained("MiniMaxAI/MiniMax-H3", quantization="bf16")
pipe.generate(
    "A Bengal tiger bounds across a shallow stream in golden morning light.",
    width=1920, height=1088, duration=5, seed=42,
    sparse_attention=True,
    checkpoint_dir="./tiger-sparse-steps",
    output="tiger.mp4",
)
```

The experimental Triton kernel targets the A100. It keeps BF16 inputs and FP32 accumulation. The first two transformer blocks use dense attention. In later eligible blocks the kernel scores groups of 128 tokens and keeps about 20% of key groups for each video query group, always including its own group and the conditioning prefix. Text and audio query groups retain dense attention. Short sequences below 8192 tokens and incompatible layouts use the regular backend. Look for `BF16 sparse attention` in the log to confirm activation.

This approximation can change motion and details. Dense attention remains the default. Use separate checkpoint directories for the two modes.

## MAGI-2 video

Experimental text-to-video support uses the [community standalone runner](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/933c6e907f3ecfbf4e5faac0ecc0f362f9d53115) and [QTIP TCQ 2-bit checkpoint](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI). Review the [MAGI community license](https://huggingface.co/sand-ai/MAGI-2/blob/main/LICENSE) before use. The external runner and weights have their own licenses.

On Linux with CUDA, Git and Python 3.11+, install the MAGI-2 extra from PyPI.

```sh
python -m pip install --upgrade "airdiffusers[magi2]"
```

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "sand-ai/MAGI-2",
    quantization="qtip2",
    low_memory=True,
    ram_cache_gb=0,
    vram_cache_gb=0,
)
path = pipe.generate(
    "A lighthouse beam sweeps across blue waves at dusk. Wind and surf.",
    output="lighthouse.mp4",
    width=640, height=352, duration=5, fps=12.5, steps=16, seed=42,
)
print(path)
```

For `sand-ai/MAGI-2` and `Alissonerdx/MAGI-2-ComfyUI`, `from_pretrained` defaults to `quantization="qtip2"`. The first call fetches a pinned Git revision and runs its Python CLI in a subprocess. It downloads 38 compressed shards (127.84 GiB), a W4A8 Qwen encoder, tokenizer and audio/video decoders. Budget 160 GiB of free local disk for the 145.8 GiB download and temporary files. AirDiffusers skips the original BF16 model and the single-file duplicate. Use a private, trusted cache directory because it stores executable code. The default is `~/.cache/airdiffusers/magi2-qtip2`. Set `cache_dir` to change it or `local_files_only=True` to reuse a complete installation offline.

Low-memory mode uses 16 experts per batch, chunks of 512 tokens and 256-pixel decode tiles. Set `low_memory=False` for the runner's default batch, chunk and tile settings. The cache values specify extra GiB of retained weights. Activations, buffers and the OS page cache also consume memory. Increase the caches only when there is headroom. Buffered reads are the default. Try `direct_io=True` on a compatible local NVMe filesystem. Each call starts a separate process and returns the saved MP4 path. The adapter aligns Qwen's requested hidden state with the third-from-last state consumed by the community encoder under Transformers 5.27.1.

A one-step Colab T4 test (256×144, 12.5 fps, seed 42, no extra weight caches) exported 13 H.264 frames and stereo AAC in 431 seconds after setup. Sampled GPU usage peaked at 4,039 MiB and the runner reported 24.87 GiB peak RSS including file-backed pages. This verifies the export path only.

### Ternary 1.6-bit experts with W6A8

Install `airdiffusers[magi2]` as shown above. Select `quantization="ternary"` (also accepted as `"lf-ternary"`) to download the [community LatentFlow weights](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/56b78a60c4d55a9777d7a5eaa51a47ff7e3136d6/lf_progressive). QTIP remains the default.

The 36 expert shards store five ternary weights per byte. Together with the W6A8 non-expert backbone they take 114.83 GiB. The W4A8 text encoder, tokenizer, decoders and optional DMD2 adapter bring the download to about 133 GiB. Allow at least 140 GiB of free disk space. The default cache is `~/.cache/airdiffusers/magi2-ternary`. An explicit shared `cache_dir` lets QTIP and ternary reuse the encoder and decoders.

On a high-RAM Colab T4 with 51 GiB of host memory, try the following settings. On smaller hosts, start with both cache values at zero. Omit `optimize_t4=True` and `cache_prompt=True` on newer GPUs.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "sand-ai/MAGI-2",
    quantization="ternary",
    lora="dmd2",
    optimize_t4=True,
    ram_cache_gb=32,
    vram_cache_gb=3,
)
video = pipe.generate(
    "A scarlet rally car drifts around a forest bend, gravel scattering "
    "and dust catching the afternoon sun. The engine roars.",
    width=640, height=352, duration=5, fps=12.5, steps=6, seed=42,
    cache_prompt=True, output="rally.mp4",
)
```

The runner streams packed expert weights, expands active batches on the GPU and applies the LoRA separately. On T4, the expert kernels convert the scales to FP32 for unpacking and use FP16 cuBLAS multiplication with BF16 outputs. W6A8 describes the stored backbone format. The backend expands those weights for computation. The community adapter is experimental and ternary renders may show color bands.

### Six-step video with the DMD2 LoRA

Pass `lora="dmd2"` to download the [community DMD2 v3 g0042 adapter](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/0600584bbf791d5372c2e45b8014d14acc8c8541/DISTILL_LORAS.md). AirDiffusers verifies the 113 MB file against a pinned SHA-256 digest and applies the adapter to the selected base model. The adapter is experimental. Use the MAGI-2 installation command above.

| Resolution | Without LoRA | With DMD2 |
| --- | ---: | ---: |
| 640 × 352 | 16 steps | 6 steps |
| 896 × 512 | 16 steps | 8 steps |
| 1280 × 720 | 16 steps | 8 steps |

These are the defaults when you omit `steps`. DMD2 uses six steps up to 640 × 352 pixels by area and eight above that. Set `steps=8` in `generate` to try more detail at the smaller size. Higher resolutions need more memory and time. The following settings target a Colab T4. Omit `optimize_t4=True` on newer CUDA GPUs.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "sand-ai/MAGI-2",
    quantization="qtip2",
    lora="dmd2",
    lora_strength=1.0,
    optimize_t4=True,
    ram_cache_gb=0,
    vram_cache_gb=3.5,
    cache_dir="/content/magi2-qtip2",
)
path = pipe.generate(
    "Two adult kickboxers spar in a sunlit dojo. Red kicks, blue blocks "
    "and counters. Wide shot, quick footwork and sharp glove impacts.",
    width=640, height=352, duration=5, fps=12.5, seed=42,
    output="fight.mp4",
)
print(path)
```

You can also pass a local MAGI-2 `.safetensors` path to `lora`. Local adapters use 16 steps unless you specify a step count. The loader expects the community runner's grouped linear `lora_A` and `lora_B` pairs. Use a unique filename for each custom adapter when resuming, because the runner identifies adapters by filename and strength. With `local_files_only=True`, the built-in adapter must already be cached. Omit `lora` to run the base model.

### 720p on a Tesla T4

Use `optimize_t4=True` with both extra weight caches at zero to leave room for activations. This example uses the standard low-memory settings and eight DMD2 steps.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "sand-ai/MAGI-2",
    quantization="qtip2",
    lora="dmd2",
    optimize_t4=True,
    ram_cache_gb=0,
    vram_cache_gb=0,
    cache_dir="/content/magi2-qtip2",
)
path = pipe.generate(
    "Two adult duelists cross swords in a sunlit seaside courtyard. "
    "Wide shot, a quick parry, then a counterattack. Steel rings in the breeze.",
    width=1280, height=720, duration=5, fps=12.5, steps=8, seed=42,
    output="duel.mp4",
)
```

The T4 runner rotates one expert head at a time and combines routed outputs in chunks of up to 16,384 rows. Above 30,000 valid tokens it processes at most four query heads together, keeping each group with its original keys and values. The full sequence remains visible to every head. At 720p and above, the runner enables expandable PyTorch memory segments unless you supplied allocator settings. These changes reduce temporary memory use. A T4 can still run close to its VRAM limit, so leave the GPU free of other workloads.

### T4 performance options

For a high-RAM Colab T4, use the same local installation above. This example uses a 24 GiB host weight cache and a 3.5 GiB GPU weight cache on a 51 GiB VM. Allow additional memory for the model, intermediate tensors, file-backed pages and the audio/video decoders.

```python
from airdiffusers import AirPipeline

pipe = AirPipeline.from_pretrained(
    "sand-ai/MAGI-2",
    quantization="qtip2",
    optimize_t4=True,
    ram_cache_gb=24,
    vram_cache_gb=3.5,
    cache_dir="/content/magi2-qtip2",
)
path = pipe.generate(
    "A lighthouse beam sweeps over blue waves at dusk. Wind and surf.",
    width=640, height=352, duration=5, fps=12.5, steps=16, seed=42,
    cache_prompt=True, reuse_experts=True, output="lighthouse.mp4",
)
```

- `optimize_t4=True` selects a separate SM75 runner. It unpacks active QTIP experts in groups with Triton, multiplies their routed rows with FP16 cuBLAS and returns BF16 outputs. It also uses memory-efficient attention with FP16 inputs. These changes can affect numerical results. The regular backend stays available.
- Buffered reads let Linux retain compressed pages between denoising steps. With the host cache set to zero the runner refreshes resident blocks near the end of the model. The OS may reclaim them. Direct I/O is incompatible with this option.
- `cache_prompt=True` saves one prompt embedding in the tuned backend directory. Treat this file as private. This helps repeated generations with the same prompt and unchanged encoder.
- `reuse_experts=True` enables the community runner's approximate expert reuse schedule. For 16 steps, steps 5, 7, 9, 11, 13 and 15 can reuse the previous routed outputs. Attention, shared layers and audio continue to run. This may change motion or detail. Leave reuse off to recompute every step.
- For long runs, set the environment variable `AIR_MAGI_RESUME=1` before generation to enable the community runner's automatic step checkpoints. Use a private cache and only resume your own trusted checkpoints. The runner loads them with Python pickle. They live under `pipe.runner.parent / "checkpoints"`. Copy them off ephemeral storage to protect against VM loss. The previous expert outputs stay in memory and may need recomputation after resuming.
