import tempfile
import unittest
from pathlib import Path

import torch

from airdiffusers._h3_checkpoint import checkpointed


class Model:
    inner_model = None

    def __init__(self, budget=4):
        self.budget = budget

    def __call__(self, x, sigma, **kwargs):
        if not self.budget:
            raise InterruptedError
        self.budget -= 1
        return torch.sin(x + sigma)


def sample(model, x, sigmas):
    old = 0
    for sigma in sigmas[:-1]:
        prediction = model(x, sigma)
        x = x + prediction * 0.5 - old
        old = prediction
    return x


class Recovery(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cfg = {"checkpoint_dir": directory.name, "seed": 42, "prompt": "jump"}
        self.args = (torch.randn(1, 32), torch.linspace(1, 0, 5))

    def test_interruption(self):
        reference = sample(Model(), *self.args)
        for _ in range(3):
            with self.assertRaises(InterruptedError):
                checkpointed(sample, self.cfg)(Model(1), *self.args)
        for calls in (1, 0):
            resumed = checkpointed(sample, self.cfg)(Model(calls), *self.args)
            self.assertTrue(torch.equal(resumed, reference))

    def test_double_digit_resume(self):
        args = (self.args[0], torch.linspace(1, 0, 21))
        run = checkpointed(sample, self.cfg)
        with self.assertRaises(InterruptedError):
            run(Model(12), *args)
        self.assertTrue(torch.equal(run(Model(8), *args), sample(Model(20), *args)))
        self.assertTrue(torch.equal(run(Model(0), *args), sample(Model(20), *args)))

    def test_mismatch_and_damage(self):
        run = checkpointed(sample, self.cfg)
        run(Model(), *self.args)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            checkpointed(sample, dict(self.cfg, seed=5))(Model(), *self.args)
        p = self.root / "step-3.safetensors"
        b = bytearray(p.read_bytes())
        b[-1] ^= 1
        p.write_bytes(b)
        with self.assertRaisesRegex(ValueError, "Damaged"):
            run(Model(), *self.args)
        p.unlink()
        with self.assertRaisesRegex(ValueError, "consecutive"):
            run(Model(), *self.args)
