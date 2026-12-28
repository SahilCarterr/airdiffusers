"""Optional, lossy disk cache for repeated denoiser reads. No custom kernels."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

GROUP = 128
CHUNK = 8192  # 1M values per temporary FP32 buffer


@dataclass
class Packed:
    data: torch.Tensor
    scales: torch.Tensor
    shape: torch.Size
    bits: int

    @property
    def nbytes(self):
        return self.data.nbytes + self.scales.nbytes

    def to(self, device, dtype):
        result = torch.empty(self.shape, device=device, dtype=dtype).view(-1, GROUP)
        for start in range(0, len(result), CHUNK):
            sl = slice(start, start + CHUNK)
            q = self.data[sl].to(device)
            if self.bits == 4:
                q = torch.stack((q >> 4, q & 15), dim=-1).flatten(1).to(torch.int8) - 7
            result[sl] = q.float() * self.scales[sl].to(device)
        return result.view(self.shape)


def pack(tensor, bits):
    rows = tensor.view(-1, GROUP)
    scales = torch.empty(len(rows), 1)
    data = torch.empty(
        len(rows), GROUP * bits // 8, dtype=torch.uint8 if bits == 4 else torch.int8
    )
    limit = (1 << (bits - 1)) - 1
    for start in range(0, len(rows), CHUNK):
        sl = slice(start, start + CHUNK)
        values = rows[sl].float()
        scale = values.abs().amax(dim=1, keepdim=True) / limit
        scale[scale == 0] = 1
        scales[sl] = scale
        q = (values / scale).round().clamp_(-limit, limit).to(torch.int8)
        if bits == 4:
            q = (q + 7).to(torch.uint8)
            q = (q[:, ::2] << 4) | q[:, 1::2]
        data[sl] = q
    return data, scales


class Compressed:
    """One cache file per executing block. Rebuild when source metadata changes."""

    def __init__(self, source, directory, bits):
        if bits not in (4, 8):
            raise ValueError("Expected 4 or 8 bits")
        self.source, self.files, self.bits = source, source.files, bits
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, keys):
        identity = ["v1", self.bits, *keys]
        for name in sorted({self.files[k] for k in keys}):
            path = (self.source.folder / name).resolve()
            metadata = path.stat()
            identity.extend((str(path), metadata.st_size, metadata.st_mtime_ns))
        return self.directory / (
            hashlib.sha256(repr(identity).encode()).hexdigest() + ".safetensors"
        )

    def _write(self, path, keys):
        tensors = {}
        for name, value in self.source.read(keys).items():
            if (
                value.ndim == 2
                and value.shape[-1] % GROUP == 0
                and value.numel() >= 16384
            ):
                data, scales = pack(value, self.bits)
                tensors[name + ".q"] = data
                tensors[name + ".scale"] = scales
            else:
                tensors[name] = value
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            save_file(tensors, tmp_path)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def read(self, keys, warm=False):
        path = self._path(keys)
        if not path.exists():
            self._write(path, keys)
        tensors = load_file(path)
        if warm:
            for tensor in tensors.values():
                tensor.reshape(-1).view(torch.uint8)[::4096].sum()
        result = {}
        for name, (_, _, param) in keys.items():
            if name in tensors:
                result[name] = tensors[name]
            else:
                result[name] = Packed(
                    tensors[name + ".q"],
                    tensors[name + ".scale"],
                    param.shape,
                    self.bits,
                )
        return result
