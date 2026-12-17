<h1 align="center">TinyDiT</h1>

<p align="center">by <a href="https://ivanmikhnenkov.com">Ivan Mikhnenkov</a></p>

<p align="center">
  A 210M-parameter text-to-image diffusion transformer trained from scratch at 256 px on one GPU,<br>
  then fine-tuned to 512 px on eight. Frozen FLUX.2 autoencoder and flan-t5-base text encoder.
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/ivanmikhnenkov/tinydit"><img src="docs/assets/demo.svg" alt="Try the demo" height="44"></a>
  <a href="https://huggingface.co/ivanmikhnenkov/tinydit-512"><img src="docs/assets/weights-512.svg" alt="Weights, 512 px" height="44"></a>
  <a href="https://huggingface.co/ivanmikhnenkov/tinydit-256"><img src="docs/assets/weights-256.svg" alt="Weights, 256 px" height="44"></a>
</p>

![Thirteen samples of the 512 px model](docs/scaling/showcase.jpg)

<p align="center"><sub>
  Thirteen samples of the 512 px model, picked by hand from four seeds of 76 fixed prompts.
  The comparisons under <a href="#results">Results</a> and in <a href="docs/scaling/README.md">docs/scaling</a> are not picked.
</sub></p>

Three stages, one page each:

1. **Pretraining** from scratch at 256 px on one GPU: [docs/pretraining](docs/pretraining/README.md), write-up
   [what actually mattered](https://huggingface.co/blog/ivanmikhnenkov/tinydit-text-to-image-from-scratch-one-gpu).
2. **Scaling** to 8 GPUs and 512 px: [docs/scaling](docs/scaling/README.md).
3. **RL post-training** (DGPO) on the 256 px model: [docs/rl](docs/rl/README.md).

Both models run with diffusers:

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("ivanmikhnenkov/tinydit-512", custom_pipeline="pipeline_tinydit",
                                         trust_remote_code=True).to("cuda")
image = pipe("a lighthouse on a rocky coast at sunset", width=640, height=416).images[0]
```

`ivanmikhnenkov/tinydit-256` loads the same way for 256 px images (`width=320, height=208`). The transformer and
pipeline are custom code in `hub/`, hence `custom_pipeline` and `trust_remote_code`.

## Results

### Scaling: 512 px on 8 GPUs

The 256 px weights fine-tuned on 8× RTX 5090 for 6.2 hours: 65k steps at batch 192, 12.6 epochs over one million
images (58% with people), 647 img/s (95% of eight times one card).

- **Scores** on 2,231 held-out photo and caption pairs, against the 256 px model enlarged 2× (lower is better):
  FD-DINOv2 −7.3% (people −8.7%), FID −10.1%.
- **Vote** with shuffled sides, one voter (me): shrunk to 256 px, the 512 px model won 17 to 6 on people and tied on
  the rest (6 to 7); at full size it won 42 to 4.
- **When:** 80% of the gain on full-size crops came in the first 3% of the run.

The trainer and its measured scaling, the ablations with their predictions, all scores and what did not improve:
[docs/scaling](docs/scaling/README.md).

![256 px model enlarged 2x next to the 512 px model](docs/scaling/before_after.jpg)

Left of each pair the 256 px model enlarged 2×, right the 512 px model; fixed prompts, first seed, nothing picked.
Readable text, clock faces and exact counts still fail. Faces are whole, but eyes, teeth and hands are often wrong:
four seeds of every hard prompt, for both models, are in [docs/scaling](docs/scaling/README.md#results).

The 512 px weights are for 512 px. Sampled at 256 px they score 23% worse on FD-DINOv2 than `tinydit-256` and frame
the image like a crop of a larger one.

### Pretraining at 256 px

400k steps, 24 epochs over 4.2M images, 3.5 days on one GPU. On its own held-out set: FID 27.0, FD-DINOv2 218,
object accuracy 90%. Sample grids, training dynamics and the sampler comparison:
[docs/pretraining](docs/pretraining/README.md). Release [`v1-pretrain`](https://github.com/ivanmikhnenkov/tinydit/releases/tag/v1-pretrain).

### RL post-training (DGPO)

On the 256 px model: alignment pass@1 0.81 → 0.85 under an independent judge, pass@64 unchanged:
RL concentrates the samples on what the base could already do. Numbers, figures, negative results and
commands in [docs/rl/README.md](docs/rl/README.md); code in `src/tinydit/rl/`, `scripts/rl/`.

## Model

| piece | what | trained |
|---|---|---|
| autoencoder | FLUX.2 AE, RGB ↔ 32-channel latent at ÷8; latents whitened per channel with cache statistics | no |
| text encoder | flan-t5-base encoder, run live per batch; long captions ≤128 tokens, short ≤48, encoded as separate sub-batches | no |
| DiT (`run1`) | dim 896, 16 blocks, 14 heads, 208.8M params | yes |

```
t ─► sinusoidal ─► MLP ─► shared Linear(dim, 6·dim) + per-block table ─► (shift, scale, gate) × 2      adaLN-single
x = x + gate₁ · SelfAttn( RMSNorm(x)·(1+scale₁) + shift₁ )     2D RoPE, QK-norm, 16 register tokens from block 3
x = x +         CrossAttn( RMSNorm(x), K/V = T5 tokens ++ 2 learned null slots )       zero-init out-proj
x = x + gate₂ · SwiGLU(   RMSNorm(x)·(1+scale₂) + shift₂ )
```

- **adaLN-single** (PixArt-α): per-block modulation matrices were 27% of the parameters for no compute;
  the saving went into depth.
- **Registers**: 16 learnable image-stream tokens (dropped before unpatchify) plus 2 learned null
  key/value slots per cross-attention, so global state and "attend to nothing" have a home other than
  a random patch or the T5 EOS state.
- **No pooled text into adaLN**: with cross-attention present it slightly hurts alignment.
- Position comes from 2D RoPE, so any latent grid works: the five training buckets here, and the 512 px
  stage's 32×32 grid with the same weights and no architectural change.

## Objective and recipe

```
x_t  = (1-t)·e + t·z,   t ~ sigmoid(N(0,1) − ln 2.8)            rectified flow, SD3 shift toward high noise
loss = mse(v, z−e) + 1.0·(1 − cos(v, z−e)) + 0.5·dispersive(block-5 features)
```

| | |
|---|---|
| optimizer | fused AdamW, lr 2e-4, betas (0.9, 0.95), wd 0, warmup 2k, grad clip 1.0; constant, then linear decay to zero over the last 25% of steps (`--decay-start`) |
| precision | bf16 autocast with fp32 master weights and optimizer state |
| EMA | 0.9999, warmed up; bf16 snapshots every 10k steps (`ema_<step>.safetensors`, 418 MB) |
| batch | 256, one aspect bucket per batch |
| compile | `torch.compile`, one static graph per bucket shape: 2.4× over eager, half the memory |
| sampling | 20 Euler steps on the same shifted schedule, CFG 4, 10% caption dropout in training |

Measured on an RTX PRO 6000 Blackwell (300 W): the real run does 0.76 s/step at batch 256 (338 img/s,
including live T5 encoding and the extra losses), so 400k steps take ~3.5 days; a concurrent ingest
sharing the GPU halves that rate (`notes/2026-09-02_benchmarks.md`).

The table is the 256 px run. The 512 px stage keeps the objective and changes the batch (24 per GPU × 8, one
gradient sync per step), the learning-rate schedule (1e-4, warm-up 1k), how long captions are cut and the data:
[docs/scaling](docs/scaling/README.md#what-changed-against-the-256-px-run).

## Data

Real photos with accurate captions, aspect ratios preserved, one synthetic mix-in for prompt adherence.
Twenty real rows of every candidate were inspected before choosing (`scripts/hfpeek.py`;
rejected sets and why in `notes/2026-09-02_dataset_research.md`).

| source | images | share of batches | long / short captions |
|---|---|---|---|
| Pexels: `bghira/photo-concept-bucket` (CDN, 640 px) + gated `animetimm/pexels-tagger-v0-w640-ws-full`, deduplicated by id | 2.8M | 60% | Qwen3-VL-30B (`zlab-princeton/i1-captions`) / CogVLM or first sentence |
| FLUX-Reason-6M, Aesthetics parts, clarity ≥ 9 and structure ≥ 9 | 1.2M | 25% | caption_detail / caption_entity |
| COCO 2017 train + GPT-4V captions (`laion/220k-GPT4Vision-captions-from-LIVIS`) | 118k | 15% | GPT-4V / the 5 human captions |

- **Buckets**: 256×256, 288×224, 224×288, 320×208, 208×320 (~256 tokens each). Real photos take the
  nearest shape (mean crop 3–5%); 4:3 and 3:4 frames go square half the time and FLUX squares are spread
  over all shapes, so no bucket is dominated by one source. Wider than 2:1 is dropped (~1%).
- **Captions per sample**: 50% long, 40% short, 10% empty.
- **Storage**: images are streamed, bucketed, encoded to a 64 KB latent and deleted; 4.2M images ≈ 265 GB.
- **Held out**: the first 1,000 rows of each source are never trained on; they give the validation loss,
  the unseen-caption grids and the FID references. `prompts/novel.txt` holds hand-written compositions.

### 512 px stage

996k images from six public sources, 58% of them with people, Pexels only from its copy on Hugging Face. Buckets
are the 256 px ones doubled (512×512, 576×448, 448×576, 640×416, 416×640); an image is enlarged at most 1.08× to
fill its bucket.

| source | images | weight | selection | long / short captions |
|---|---|---|---|---|
| Pexels, gated HF copy `animetimm/pexels-tagger-v0-w640-ws-full` | 370k | 37% | people and other photos 70:30 | i1 Qwen3-VL caption1 / CogVLM or its first sentence |
| Megalith-10M (public domain, CC0): `moondream/megalith-mdqa` | 180k | 18% | random | i1 Qwen3-VL caption1 / Moondream |
| CommonCatalog CC-BY: `data-archetype/commoncatalog_cc_by_3m_1024` | 180k | 18% | people 70:30 | the set's caption / its first sentence |
| Open Images V7: `Fhrozen/openimages-narratives-v2` | 90k | 9% | people 70:30; no engravings, drawings, illustrations, paintings | Qwen3-VL / its first sentence |
| COCO 2017 train, licence BY, BY-SA or no known restrictions | 26k | 3% | every permissive image large enough (25.7k of 30.8k) | GPT-4V / the 5 human captions |
| FLUX-Reason-6M Aesthetics, clarity and structure ≥ 9 | 150k | 15% | captions that name no person | caption_detail / caption_entity |

"People" is a person word in the first two sentences of the long caption (stored per row as `ppl`). The generated
images (FLUX-Reason) are taken only where the caption names no person, so the people in training come from real
photographs. Rows also carry `long_tok`, the T5 token count of every
sentence of every long caption, so the loader can pick whole sentences up to the token budget. The cache
keeps the pretrained model's `stats.json`. Layout: `notes/CONTRACTS.md`.

## Evaluation (dashboard)

| what | cadence |
|---|---|
| loss (mse / cos / disp), grad norm, lr, img/s | 20 steps |
| held-out loss, per source; fixed-prompt filmstrip | 500 steps |
| grids of held-out captions in all five shapes + novel prompts; CLIP, PickScore, HPSv2.1 | 5k steps |
| FID and FD-DINOv2 vs 3,000 held-out images; object accuracy (80 COCO classes × 4 seeds, Faster R-CNN) | 10k steps |

PickScore and HPSv2.1 are the reward-model family of the RL stage, so their pretraining curves
are its baselines. Every chart has an ⓘ explaining the metric, its direction and range.

## Reproduce

Each stage's commands are on its page: [pretraining](docs/pretraining/README.md#reproduce),
[scaling](docs/scaling/README.md#reproduce), [RL](docs/rl/README.md#reproduce).
