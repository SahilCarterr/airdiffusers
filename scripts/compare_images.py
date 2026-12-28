"""Full-resolution RGB comparison. Requires lpips and scikit-image."""

import argparse
import json

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument(
        "--alex-weights",
        help="Optional LPIPS v0.1 AlexNet linear weights in torch zip format",
    )
    args = parser.parse_args()
    a, b = [
        np.array(Image.open(path).convert("RGB"))
        for path in (args.reference, args.candidate)
    ]
    if a.shape != b.shape:
        raise ValueError(f"Image dimensions differ: {a.shape}, {b.shape}")
    model = lpips.LPIPS(
        net="alex", version="0.1", model_path=args.alex_weights, verbose=False
    ).eval()

    def tensor(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1

    print(
        json.dumps(
            {
                "width": a.shape[1],
                "height": a.shape[0],
                "lpips_alex_v0.1": model(tensor(a), tensor(b)).item(),
                "ssim_rgb": structural_similarity(a, b, data_range=255, channel_axis=2),
                "psnr_db": float(peak_signal_noise_ratio(a, b, data_range=255))
                if not np.array_equal(a, b)
                else None,
                "identical": bool(np.array_equal(a, b)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
