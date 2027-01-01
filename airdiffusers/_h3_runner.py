"""Private subprocess. The working directory is the pinned ComfyUI checkout."""

import gc
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path


def encode(frames, audio, cfg):
    import imageio_ffmpeg
    import soundfile as sf
    import torch

    count = cfg["frames"]
    rate = audio["sample_rate"]
    samples = audio["waveform"][0].cpu().float().T[: count * rate // 24]
    if (
        len(samples) != count * rate // 24
        or len(frames) < count
        or not torch.isfinite(samples).all()
    ):
        raise ValueError("Invalid or short H3 output")
    wav = Path(cfg["output"]).with_suffix(".wav")
    sf.write(wav, samples.numpy(), rate)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{cfg['width']}x{cfg['height']}",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-i",
        str(wav),
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        cfg["output"],
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for frame in frames[:count]:
                if (
                    tuple(frame.shape) != (cfg["height"], cfg["width"], 3)
                    or not torch.isfinite(frame).all()
                ):
                    raise ValueError("Invalid H3 frame")
                proc.stdin.write(
                    (frame.clamp(0, 1) * 255).round().byte().cpu().numpy().tobytes()
                )
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def run(cfg):
    sys.path.insert(0, str(Path.cwd()))
    import comfy.model_management as mm
    import nodes
    import torch
    from comfy_extras import nodes_custom_sampler as sam
    from comfy_extras.nodes_audio import vae_decode_audio
    from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
    from safetensors.torch import save_file

    w = cfg["weights"]
    start = time.monotonic()

    def offload():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        print(
            "Elapsed seconds",
            round(time.monotonic() - start, 2),
            "Peak CUDA GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )

    with torch.inference_mode():
        print("Encoding prompt")
        clip = nodes.CLIPLoader().load_clip(w["text_encoders"], "minimax")[0]
        length = cfg["frames"] + (5 - cfg["frames"]) % 17
        cond = MiniMaxH3ImageToVideo.execute(
            clip, None, cfg["prompt"], cfg["width"], cfg["height"], length
        )
        positive, latent = cond[0], cond[1]
        del clip, cond
        offload()
        print("Sampling", length, "frames")
        model = nodes.UNETLoader().load_unet(w["diffusion_models"], "default")[0]
        if cfg.get("attention") == "bf16_sparse_v1":
            from _h3_sparse import SparseH3

            sparse = SparseH3()
            model.model_options["transformer_options"][
                "optimized_attention_override"
            ] = sparse
        if "loras" in w:
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(
                model, w["loras"], 1.0
            )[0]
        if cfg["context"] and length > cfg["context"]:
            model = MiniMaxH3ContextWindowsNode.execute(
                model, cfg["context"], 39, "pyramid", True
            )[0]
        sigmas = sam.BasicScheduler.execute(model, "simple", cfg.get("steps", 4), 1.0)[
            0
        ]
        sampler = sam.KSamplerSelect.execute("res_multistep")[0]
        if cfg.get("checkpoint_dir"):
            from _h3_checkpoint import checkpointed

            sampler.sampler_function = checkpointed(sampler.sampler_function, cfg)
        result = sam.SamplerCustomAdvanced.execute(
            sam.RandomNoise.execute(cfg["seed"])[0],
            sam.BasicGuider.execute(model, positive)[0],
            sampler,
            sigmas,
            latent,
        )[0]
        if cfg["latents"]:
            video, audio = result["samples"].unbind()
            save_file(
                {"video": video.cpu().contiguous(), "audio": audio.cpu().contiguous()},
                cfg["latents"],
            )
        del model, positive, latent
        offload()
        print("Decoding audio")
        vae = nodes.VAELoader().load_vae(w["vae"])[0]
        sound = vae_decode_audio(vae, result)
        del vae
        offload()
        if not cfg["crisp"]:
            print("Decoding with stock H3 video VAE", cfg["decoder"])
            decoder = nodes.VAELoader().load_vae(cfg["decoder"])[0]
        else:
            print("Decoding with CrispVAE")
            spec = importlib.util.spec_from_file_location(
                "air_crisp", Path.cwd().parent / cfg["crisp"] / "__init__.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            decoder = module.NODE_CLASS_MAPPINGS["MiniMaxH3CrispVAELoader"]().load(
                cfg["decoder"]
            )[0]
        frames = nodes.VAEDecode().decode(decoder, result)[0]
        offload()
        encode(frames, sound, cfg)


if __name__ == "__main__":
    run(json.load(sys.stdin))
