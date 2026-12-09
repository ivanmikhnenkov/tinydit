"""Assemble the diffusers layout of the Hub repo ivanmikhnenkov/tinydit-256:

    model_index.json  pipeline_tinydit.py  README.md
    transformer/  config.json (incl. latent whitening stats)  transformer_tinydit.py  diffusion_pytorch_model.safetensors
    text_encoder/ tokenizer/   flan-t5-base encoder (fp32) and its tokenizer files as published by Google
    vae/                       FLUX.2 autoencoder as published in black-forest-labs/FLUX.2-dev (Apache 2.0)
    scheduler/                 FlowMatchEulerDiscreteScheduler, shift 2.8

The transformer weights are the released bf16 EMA file copied byte for byte (same parameter names), after a
strict load into TinyDiTTransformer2DModel. The root model.safetensors / config.json / stats.json of the
original release stay in the repo for tinydit's own code and the Space; `_ignore_files` keeps diffusers from
downloading the root weights a second time. FLUX.2-dev is gated, so fetching its vae/ needs HF_TOKEN.

    python hub/export.py --out out/hub/tinydit-256
    hf upload ivanmikhnenkov/tinydit-256 out/hub/tinydit-256 .

A fine-tune (tinydit-512) reuses the frozen parts of an export that already exists and needs no download:

    python hub/export.py --base out/hub/tinydit-256 --release out/models/tinydit-256 --out out/hub/tinydit-512 \
        --weights out/runs/r/ema_0065000.safetensors --sample-size 512 --card hub/model_card_512.md

--base gives text_encoder/, tokenizer/, vae/, scheduler/ and the transformer config; --release the original-layout
config.json and stats.json. The new weights are loaded strictly and copied byte for byte, here too.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
T5_FILES = ["config.json", "model.safetensors", "spiece.model", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json"]


def fetch(models: str) -> dict[str, str]:
    os.makedirs(models, exist_ok=True)
    return {
        "release": snapshot_download("ivanmikhnenkov/tinydit-256", local_dir=os.path.join(models, "tinydit-256"),
                                     allow_patterns=["model.safetensors", "config.json", "stats.json"]),
        "t5": snapshot_download("google/flan-t5-base", local_dir=os.path.join(models, "t5"), allow_patterns=T5_FILES),
        "vae": os.path.join(snapshot_download("black-forest-labs/FLUX.2-dev", local_dir=os.path.join(models, "flux2-dev"),
                                              allow_patterns=["vae/*"]), "vae"),
    }


def finetune(a):
    """tinydit-512: --base's frozen parts and transformer config with --weights, at --sample-size."""
    from safetensors import safe_open
    sys.path.insert(0, HERE)
    from transformer_tinydit import TinyDiTTransformer2DModel
    cfg = {k: v for k, v in json.load(open(os.path.join(a.base, "transformer", "config.json"))).items() if not k.startswith("_")}
    model = TinyDiTTransformer2DModel(**{**cfg, "sample_size": a.sample_size})
    model.load_state_dict(load_file(a.weights), strict=True)
    with safe_open(a.weights, "pt") as f: md = f.metadata() or {}
    os.makedirs(a.out, exist_ok=True); d = os.path.join(a.out, "transformer")
    model.save_config(d)
    shutil.copyfile(a.weights, os.path.join(d, "diffusion_pytorch_model.safetensors"))
    shutil.copyfile(os.path.join(HERE, "transformer_tinydit.py"), os.path.join(d, "transformer_tinydit.py"))
    for sub in ("text_encoder", "tokenizer", "vae", "scheduler"):
        shutil.copytree(os.path.join(a.base, sub), os.path.join(a.out, sub), dirs_exist_ok=True)
    shutil.copyfile(os.path.join(a.base, "model_index.json"), os.path.join(a.out, "model_index.json"))
    shutil.copyfile(os.path.join(HERE, "pipeline_tinydit.py"), os.path.join(a.out, "pipeline_tinydit.py"))
    shutil.copyfile(a.card, os.path.join(a.out, "README.md"))
    for f in ("showcase.jpg", "before_after.jpg"):                                  # the card's figures
        fig = os.path.join(HERE, "..", "docs", "scaling", f)
        if os.path.exists(fig): shutil.copyfile(fig, os.path.join(a.out, f))
    # the original layout, for tinydit's own code
    rel = json.load(open(os.path.join(a.release, "config.json"))); k = a.sample_size // 256
    rel.update(training_shapes=[[w * k, h * k] for w, h in rel["training_shapes"]], step=int(md.get("step", 0)),
               pos_scale=float(md.get("pos_scale", 1.0)), finetuned_from=f"ivanmikhnenkov/tinydit-256, step {rel['step']}")
    json.dump(rel, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    shutil.copyfile(os.path.join(a.release, "stats.json"), os.path.join(a.out, "stats.json"))
    shutil.copyfile(a.weights, os.path.join(a.out, "model.safetensors"))
    print(f"  transformer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, strict load ok, step {rel['step']}; wrote {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="out/hub/tinydit-256")
    p.add_argument("--models", default="out/models", help="where the release, T5 and VAE are downloaded")
    p.add_argument("--base", default="", help="an existing export to take the frozen parts from (fine-tune export)")
    p.add_argument("--release", default="", help="with --base: directory holding the original-layout config.json and stats.json")
    p.add_argument("--weights", default="", help="with --base: the fine-tuned EMA weights (.safetensors)")
    p.add_argument("--sample-size", type=int, default=512); p.add_argument("--card", default=os.path.join(HERE, "model_card_512.md"))
    a = p.parse_args()
    if a.base: return finetune(a)
    src = fetch(a.models)
    os.makedirs(a.out, exist_ok=True)

    sys.path.insert(0, HERE)
    from transformer_tinydit import TinyDiTTransformer2DModel
    rel = json.load(open(os.path.join(src["release"], "config.json")))
    stats = json.load(open(os.path.join(src["release"], "stats.json")))
    model = TinyDiTTransformer2DModel(
        in_channels=rel["latent_ch"], patch_size=rel["patch"], hidden_size=rel["dim"], num_layers=rel["depth"],
        num_attention_heads=rel["heads"], text_dim=rel["ctx_dim"], num_registers=rel["n_registers"],
        register_block=rel["register_block"], num_null_tokens=rel["n_null"],
        latents_mean=stats["mean"], latents_std=stats["std"])
    weights = os.path.join(src["release"], "model.safetensors")
    model.load_state_dict(load_file(weights), strict=True)
    d = os.path.join(a.out, "transformer")
    model.save_config(d)
    shutil.copyfile(weights, os.path.join(d, "diffusion_pytorch_model.safetensors"))
    shutil.copyfile(os.path.join(HERE, "transformer_tinydit.py"), os.path.join(d, "transformer_tinydit.py"))
    print(f"  transformer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, strict load ok")

    from transformers import T5EncoderModel
    T5EncoderModel.from_pretrained(src["t5"]).save_pretrained(os.path.join(a.out, "text_encoder"))
    os.makedirs(os.path.join(a.out, "tokenizer"), exist_ok=True)
    for fn in T5_FILES[2:]:
        shutil.copyfile(os.path.join(src["t5"], fn), os.path.join(a.out, "tokenizer", fn))
    os.makedirs(os.path.join(a.out, "vae"), exist_ok=True)
    for fn in ("config.json", "diffusion_pytorch_model.safetensors"):
        shutil.copyfile(os.path.join(src["vae"], fn), os.path.join(a.out, "vae", fn))

    from diffusers import FlowMatchEulerDiscreteScheduler
    import diffusers
    FlowMatchEulerDiscreteScheduler(shift=rel["sampler"]["shift"]).save_pretrained(os.path.join(a.out, "scheduler"))
    index = {
        "_class_name": "TinyDiTPipeline",         # a string, as the Hub's parser expects; diffusers finds the class
                                                  # through custom_pipeline="pipeline_tinydit" (the file below)
        "_diffusers_version": diffusers.__version__,
        "_ignore_files": ["model.safetensors"],   # the original-layout copy at the repo root, for tinydit's own code
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["transformer_tinydit", "TinyDiTTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }
    json.dump(index, open(os.path.join(a.out, "model_index.json"), "w"), indent=2)
    shutil.copyfile(os.path.join(HERE, "pipeline_tinydit.py"), os.path.join(a.out, "pipeline_tinydit.py"))
    shutil.copyfile(os.path.join(HERE, "model_card.md"), os.path.join(a.out, "README.md"))
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
