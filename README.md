# AirDiffusers

Experimental inference-time weight streaming for diffusion transformers, inspired by [AirLLM](https://github.com/lyogavin/airllm).

The first experiment uses a miniature [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) transformer from Hugging Face Diffusers. It uses random weights and synthetic image and text tokens. No checkpoint download is required.

## Run the experiment

With Python 3.12, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[h3]'
python -m unittest discover -s tests -v
```

[The test](tests/test_h3.py) computes reference outputs for all six output heads, saves three transformer blocks to separate temporary Safetensors files, and moves their parameters to the meta device. Each DiskBlock loads its weights for one call. The test checks exact CPU output equality and verifies that the blocks hold only meta parameters after each pass.

## Scope

This prototype still builds the tiny model in memory to create the test files. It does not yet load the original sharded checkpoint, stream the text encoder, decode images, or enforce a memory budget. The six comparisons are independent forward passes, not a sampling loop.

The next milestone is to read block tensors directly from indexed checkpoint shards and measure peak memory and latency against resident inference.

## Colab GPU check

With an authenticated Colab CLI, run `sh scripts/test_colab.sh`. This sends the streaming module and test source to a temporary T4 runtime, installs dependencies there, and runs the same comparison on CUDA. Colab quota or compute charges may apply.
