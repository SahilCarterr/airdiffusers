"""AirLLM's pre/post hooks adapted for indexed Safetensors and repeated DiT passes.

Derived from AirLLM airllm_base.py (Apache-2.0, see NOTICE). Replaces
per-layer checkpoint conversion with direct shard lookups, preserves buffers
and restores the original meta parameters even when a forward fails.
"""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open


class Shards:
    def __init__(self, folder):
        self.folder = Path(folder)
        index = list(self.folder.glob("*.safetensors.index.json"))
        if index:
            self.files = json.loads(index[0].read_text())["weight_map"]
        else:
            (path,) = self.folder.glob("*.safetensors")
            with safe_open(path, framework="pt") as f:
                self.files = dict.fromkeys(f.keys(), path.name)
        if any(Path(name).name != name for name in self.files.values()):
            raise ValueError("Invalid checkpoint shard name")

    def read(self, keys, warm=False):
        groups = defaultdict(list)
        for key in keys:
            groups[self.files[key]].append(key)
        result = {}
        for file, names in groups.items():
            with safe_open(self.folder / file, framework="pt", device="cpu") as f:
                for name in names:
                    tensor = f.get_tensor(name)
                    # Fault pages in on the worker, without a second weight copy.
                    if warm and tensor.numel():
                        tensor.reshape(-1).view(torch.uint8)[::4096].sum()
                    result[name] = tensor
        return result


class Stream:
    """One sequential group of blocks, optionally prefetching one ahead."""

    def __init__(
        self, model, names, source, device, prefetch=False, max_prefetch_bytes=None
    ):
        self.source, self.device = source, device
        self.groups, self.handles = [], []
        self.max_prefetch_bytes = max_prefetch_bytes
        self.pending = None
        self.executor = ThreadPoolExecutor(1) if prefetch else None
        self.loads = self.bytes = self.largest = 0
        for idx, name in enumerate(names):
            module = model.get_submodule(name)
            group = {}
            for key, param in module.named_parameters():
                parent, _, attr = key.rpartition(".")
                full = f"{name}.{key}"
                if not param.is_meta or full not in source.files:
                    raise ValueError(
                        f"Expected meta parameter and checkpoint entry for {full}"
                    )
                group[full] = (module.get_submodule(parent), attr, param)
            self.groups.append(group)
            module._airllm_idx = idx
            self.handles.append(module.register_forward_pre_hook(self._pre_hook))
            self.handles.append(
                module.register_forward_hook(self._post_hook, always_call=True)
            )

    def _pre_hook(self, module, args):
        idx = module._airllm_idx
        if self.pending is not None and self.pending[0] == idx:
            _, future = self.pending
            self.pending = None
            state = future.result()
        else:
            self.drain()
            state = self.source.read(self.groups[idx])
        size = 0
        for name, (parent, attr, param) in self.groups[idx].items():
            value = state[name]
            if value.shape != param.shape:
                raise ValueError(f"{name}: expected {param.shape}, got {value.shape}")
            size += value.nbytes
            setattr(
                parent,
                attr,
                torch.nn.Parameter(value.to(self.device, param.dtype), False),
            )
        self.loads += 1
        self.bytes += size
        self.largest = max(self.largest, size)
        if self.executor and idx + 1 < len(self.groups):
            nxt = idx + 1
            planned = sum(param.nbytes for _, _, param in self.groups[nxt].values())
            if (
                self.max_prefetch_bytes is not None
                and planned > self.max_prefetch_bytes
            ):
                return
            self.pending = (
                nxt,
                self.executor.submit(self.source.read, self.groups[nxt], True),
            )

    def _post_hook(self, module, args, output):
        for parent, attr, original in self.groups[module._airllm_idx].values():
            setattr(parent, attr, original)

    def drain(self):
        if self.pending:
            _, future = self.pending
            self.pending = None
            future.cancel()
            if not future.cancelled():
                future.result()

    def close(self):
        if self.executor:
            self.executor.shutdown(cancel_futures=True)
        self.pending = None
        for handle in self.handles:
            handle.remove()


class MmapEmbedding(torch.nn.Module):
    """Adapted from AirLLM utils.MmapEmbedding. Gather only requested rows on CPU."""

    def __init__(self, source, key, weight):
        super().__init__()
        self.source, self.key = source, key
        self.weight = weight
        self.num_embeddings, self.embedding_dim = weight.shape

    def forward(self, input_ids):
        table = self.source.read([self.key])[self.key]
        if table.shape != self.weight.shape:
            raise ValueError(f"Embedding shape mismatch for {self.key}")
        rows = torch.nn.functional.embedding(input_ids.cpu(), table)
        return rows.to(input_ids.device, self.weight.dtype)
