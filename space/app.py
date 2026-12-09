"""Hugging Face Space for tinydit (ZeroGPU): prompt -> image with the 512 px model or its 256 px base, with an optional
view of the sampling trajectory. Everything loads once at startup; ZeroGPU attaches the GPU per request.
space/tinydit/ is a copy of model.py, rope.py, text.py and schedule.py from src/tinydit/."""
import json, os, torch, gradio as gr
try:
    import spaces; GPU = spaces.GPU
except Exception:                                   # local run without the spaces package
    def GPU(*a, **k): return (lambda f: f) if not callable(a[0] if a else None) else a[0]
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
import diffusers
from tinydit.model import TinyDiT
from tinydit import text as T, schedule

DEV = "cuda" if torch.cuda.is_available() or os.environ.get("SPACES_ZERO_GPU") else "cpu"
REPOS = {"tinydit-512": "ivanmikhnenkov/tinydit-512", "tinydit-256 (the base model)": "ivanmikhnenkov/tinydit-256"}
SHAPES = ["1:1", "4:3", "3:4", "3:2", "2:3"]            # the order of training_shapes in both repos' config.json


def load(repo):
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    m = TinyDiT(latent_ch=cfg["latent_ch"], ctx_dim=cfg["ctx_dim"], dim=cfg["dim"], depth=cfg["depth"], heads=cfg["heads"],
                n_registers=cfg["n_registers"], register_block=cfg["register_block"], n_null=cfg["n_null"],
                pos_scale=cfg.get("pos_scale") or 1.0).eval()
    sd = load_file(hf_hub_download(repo, "model.safetensors")); own = m.state_dict()
    m.load_state_dict({k: v.to(own[k].dtype) for k, v in sd.items()})
    shapes = [tuple(x) for x in cfg["training_shapes"]]; assert len(shapes) == len(SHAPES), shapes
    return {"cfg": cfg, "model": m.to(DEV), "shapes": shapes}


M = {name: load(repo) for name, repo in REPOS.items()}; FIRST = next(iter(M))
stats = json.load(open(hf_hub_download(REPOS[FIRST], "stats.json")))
tok, enc = T.load(snapshot_download("google/flan-t5-base", allow_patterns=["*.json", "*.model", "model.safetensors"]), device="cpu", dtype=torch.float32)
vae = diffusers.AutoencoderKLFlux2.from_pretrained(REPOS[FIRST], subfolder="vae", torch_dtype=torch.float32).eval()
enc.to(DEV); vae.to(DEV)
mean = torch.tensor(stats["mean"]).view(1, -1, 1, 1).to(DEV); std = torch.tensor(stats["std"]).view(1, -1, 1, 1).to(DEV)


def to_img(z):
    x = vae.decode((z * std + mean).float()).sample.clamp(-1, 1)
    return ((x[0].permute(1, 2, 0) + 1) * 127.5).round().byte().cpu().numpy()


@GPU(duration=60)
@torch.no_grad()
def generate(prompt, which, shape, steps, cfgs, seed, show_traj):
    if not prompt.strip(): raise gr.Error("Write a prompt first.")
    m = M[which]; cfg, model = m["cfg"], m["model"]; W, H = m["shapes"][SHAPES.index(shape)]; steps = int(steps)
    ctx, msk = T.embed_mixed(tok, enc, [prompt], [len(prompt.split()) > 30], device=DEV); ctx = ctx.float()
    nctx0, nmsk0 = T.embed(tok, enc, [""], T.MAX_SHORT, device=DEV)
    L = ctx.shape[1]; nctx = torch.zeros(1, L, ctx.shape[2], device=DEV); nctx[:, :nctx0.shape[1]] = nctx0.float()
    nmsk = torch.zeros(1, L, dtype=torch.bool, device=DEV); nmsk[:, :nmsk0.shape[1]] = nmsk0
    g = torch.Generator(device=DEV).manual_seed(int(seed)); x = torch.randn(1, cfg["latent_ch"], H // 8, W // 8, device=DEV, generator=g)
    ts = schedule.shift(steps, cfg["sampler"]["shift"], device=DEV); traj = []
    keep = set(int(round(i)) for i in torch.linspace(0, steps - 1, 6).tolist()) if show_traj else set()
    for i in range(steps):
        t = ts[i].expand(1); dt = ts[i + 1] - ts[i]
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([ctx, nctx]), torch.cat([msk, nmsk])).float()
        vc, vu = v.chunk(2); vg = vu + float(cfgs) * (vc - vu)
        if i in keep: traj.append((to_img(x + (1 - ts[i]) * vg), f"prediction at step {i+1}/{steps}, t={float(ts[i]):.2f}"))
        x = x + vg * dt
    return to_img(x), traj


SIZES = "; ".join(f"{name.split()[0]}: " + ", ".join(f"{w}×{h}" for w, h in m["shapes"]) for name, m in M.items())


with gr.Blocks(title="tinydit") as demo:
    gr.Markdown("# tinydit\nA 210M text-to-image diffusion transformer trained from scratch at 256 px on one GPU, then fine-tuned to 512 px "
                "on eight. Defaults are the training-time sampler (20 steps, CFG 4). "
                "[Code](https://github.com/ivanmikhnenkov/tinydit) · [How it was scaled](https://github.com/ivanmikhnenkov/tinydit/blob/main/docs/scaling/README.md) · "
                "Weights: [512 px](https://huggingface.co/ivanmikhnenkov/tinydit-512), [256 px](https://huggingface.co/ivanmikhnenkov/tinydit-256) · "
                "[ivanmikhnenkov.com](https://ivanmikhnenkov.com)")
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Prompt", value="a red tractor parked next to a blue rowing boat on a sandy beach", lines=3)
            which = gr.Radio(list(M), value=FIRST, label="Model")
            shape = gr.Dropdown(SHAPES, value=SHAPES[0], label="Shape (width : height)", info=SIZES)
            steps = gr.Slider(4, 50, value=20, step=1, label="Steps"); cfgs = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="Guidance (CFG)")
            seed = gr.Number(value=0, precision=0, label="Seed"); show_traj = gr.Checkbox(value=True, label="Show how the image forms (6 intermediate predictions)")
            btn = gr.Button("Generate", variant="primary")
        with gr.Column(scale=1):
            out = gr.Image(label="Result", type="numpy")
            traj = gr.Gallery(label="The model's prediction of the final image along the sampling steps", columns=3, height=260)
    gr.Examples([["a mountain lake at sunrise with mist over the water", FIRST, "1:1", 20, 4.0, 100, True],
                 ["a lighthouse on a rocky coast at sunset", FIRST, "3:2", 20, 4.0, 1, True],
                 ["A golden retriever wearing sunglasses sitting on a yellow armchair", FIRST, "1:1", 20, 4.0, 103, True],
                 ["A close-up portrait of an elderly fisherman with a weathered face and a grey beard, wearing a yellow raincoat, overcast light", FIRST, "2:3", 20, 4.0, 100, True]],
                inputs=[prompt, which, shape, steps, cfgs, seed, show_traj])
    btn.click(generate, [prompt, which, shape, steps, cfgs, seed, show_traj], [out, traj])
    prompt.submit(generate, [prompt, which, shape, steps, cfgs, seed, show_traj], [out, traj])

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
