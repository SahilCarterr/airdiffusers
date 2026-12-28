"""One text-only MiniMax H3 conditioning entry per pipeline.

Use the pinned stable-diffusion.cpp DGL interface. Only the text tensors survive
between calls. Noise, six Euler steps and decoding run anew for every seed.
"""

from pathlib import Path

_HEADER = """# version: 0.0.0
var {
    model_path = ""
    vae_path = ""
    text_path = ""
    prompt = ""
    width = 2048
    height = 2048
    seed = 42
}
fn main() {
    net = load_dit(model_path, family = "minimax_h3_image", params_backend = "disk", model_args = "minimax_h3_attn_chunk_budget=0.03125")
    vae = load_vae(vae_path, family = "minimax_h3_image", params_backend = "disk")
"""

_ENCODE = """
    text = load_text_encoder(text_path, family = "minimax_h3_image", params_backend = "disk")
    c = encode_prompt(text, prompt, width = width, height = height)
    tensor::save("cross.npy", c.crossattn)
    tensor::save("tags.npy", c.token_types)
"""

_REUSE = """
    c = {crossattn = tensor::load("cross.npy"), token_types = tensor::load("tags.npy")}
"""

_GENERATE = """
    predict = predictor(net, c, video_sigma_shift = 1)
    rng = make_rng("cpu", seed = seed)
    base = tensor::unsqueeze(tensor::zeros(latent_shape(vae, width = width, height = height)), axis = 2)
    sigmas = tensor::vector([1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0], dtype = "f32")
    init = add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(init, sigmas, predict = predict, method = "euler", rng = rng)
    image = vae_decode(vae, dit_to_vae_latents(vae, latent))
    return image::save("image.png", image)
}
"""


class PromptCache:
    def __init__(self):
        self.entry = None

    def prepare(self, command, folder, prompt, width, height, seed):
        def option(flag):
            return command[command.index(flag) + 1]

        encoder = Path(option("--llm"))
        stat = encoder.stat()
        key = (prompt, width, height, encoder, stat.st_mtime_ns, stat.st_size)
        entry = self.entry
        hit = entry is not None and key == entry[0]
        if hit:
            (folder / "cross.npy").write_bytes(entry[1])
            (folder / "tags.npy").write_bytes(entry[2])
        script = folder / "h3.dgl"
        script.write_text(_HEADER + (_REUSE if hit else _ENCODE) + _GENERATE)
        args = [command[0], "-M", "dgl", "--script", str(script)]
        for flag in ("--segmented-compute", "--max-vram", "--max-ram"):
            args.extend([flag, option(flag)])
        values = {
            "model_path": option("--diffusion-model"),
            "vae_path": option("--vae"),
            "width": width,
            "height": height,
            "seed": seed,
        }
        if not hit:
            values.update(text_path=encoder, prompt=prompt)
        for name, value in values.items():
            args.extend(["--dgl-arg", f"{name}={value}"])
        return args, key, hit

    def remember(self, folder, key):
        self.entry = (
            key,
            (folder / "cross.npy").read_bytes(),
            (folder / "tags.npy").read_bytes(),
        )
