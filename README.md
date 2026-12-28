# AirDiffusers

Run [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) from disk using the model's Diffusers-format Safetensors files. This experimental inference library adapts [AirLLM](https://github.com/lyogavin/airllm)'s layer hooks, prefetching and memory-mapped embedding lookup to the H3 image pipeline.

## Getting started

Use Python 3.11 or newer on Linux with a CUDA build of PyTorch and matching torchvision for GPU inference. Install the package from this checkout in a virtual environment. The first run downloads about **135 GB** to the Hugging Face cache. Allow additional free space for downloads. Use an SSD and set `HF_HOME` before running if your home drive is small.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[h3]'
python -m airdiffusers 'A red fox in a snowy pine forest at sunrise' --output fox.png
```

The CLI reports elapsed time after model setup, peak process RSS on Linux/macOS, peak PyTorch CUDA allocation and logical weight traffic. RSS includes mapped pages and library overhead. CUDA allocation excludes driver memory. Logical traffic counts streamed modules and excludes VAE and sparse embedding lookups. Disk reads depend on the OS page cache.

```python
import torch
from airdiffusers import AirPipeline

with AirPipeline.from_pretrained("MiniMaxAI/MiniMax-H3-Image", device="cuda") as pipe:
    result = pipe(
        "A red fox in a snowy pine forest at sunrise",
        generator=torch.Generator().manual_seed(42),
        width=2048, height=2048,
    )
    result.images[0].save("fox.png")
```

For editing, pass a PIL image or list of images as `image=` and refer to them as `<Picture 1>`, `<Picture 2>`, etc. The CLI accepts repeated `--image path.png` options. Use one request at a time and keep the context manager open for repeated calls. Calling `.to()` on the entire pipeline would interfere with streaming.

## Memory and speed

* The Qwen3-VL text encoder gathers embedding rows on CPU. Only the first 50 decoder layers execute. H3 uses the hidden state before final normalization. The vision branch runs only for edits.
* The denoiser reads the token refiner, transformer blocks and output heads as needed. The upstream modular pipeline handles layout, rotary positions, six sampling steps and the matching head for each step. Each full pass visits approximately 66 GB of weights. A slow disk can make inference take tens of minutes.
* The VAE loads its encoder or decoder for that phase and retains those weights across tiles. It uses H3's default overlapping tiles. Activations, the VAE phase, optional vision encoder and CUDA runtime all contribute to peak memory.
* Start with prefetch disabled. Set `prefetch=True` or `--prefetch` to warm the next block on a CPU worker. `max_prefetch_bytes` skips prefetch for blocks whose uncompressed parameter size exceeds that threshold. It does not cap total RAM or VRAM.
* The default minimum canvas area is 2048 × 2048. For a smaller experimental run, set `--width 1024 --height 1024 --min-generation-area 1048576`. Quality can change. Reducing the canvas saves activation memory while leaving weight traffic similar.
* For an existing snapshot, supply its directory as `--model` or the first argument of `from_pretrained`. It must contain `modular_model_index.json`, `processor/`, `tokenizer/`, `scheduler/`, `text_encoder/`, `transformer_diffusers/` and `vae_diffusers/`. Use `--offline` to disable Hub downloads.

### Experimental disk compression

```sh
python -m airdiffusers 'A lighthouse above the sea' --compression int8 --compression-dir ./h3-int8
```

`int8` and `int4` cache large denoiser matrices as symmetric groups of 128 values with FP32 scales. The first use writes additional files and may be slower. Keep the original checkpoint. The cache reduces subsequent disk traffic, but each block is expanded into its compute dtype before execution. Compression is lossy and may affect image quality. Use a separate cache directory outside the checkpoint. Cache keys use file paths, sizes and modification times. Clear the cache if replacing files while preserving that metadata.

## Tests

```sh
python -m unittest discover -s tests -v
sh scripts/test_colab.sh
```

The Colab CLI command sends the package and tests to an ephemeral GPU runtime. It tries G4, A100, L4 and finally T4 on allocation failure and consumes Colab quota. Tests use miniature random models and synthetic tokenization. They compare text-to-image and reference editing against the in-memory Diffusers pipeline, exercise exception cleanup and verify the compressed cache separately. They do not download full weights.

## Attribution and model terms

See [NOTICE](NOTICE) and [the Apache 2.0 license](LICENSE) for AirLLM code attribution. Model weights are downloaded separately and use the [MiniMax H3 Image community license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE).
