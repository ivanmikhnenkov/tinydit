# tinydit

A 210M-parameter text-to-image diffusion transformer trained from scratch: 400k steps at 256 px on one GPU,
then a fine-tune to 512 px on eight. The autoencoder (FLUX.2) and the text encoder (flan-t5-base) are frozen.

![samples of the 512 px model](docs/scaling/showcase.jpg)

The 512 px model. These twelve are picked by hand from four seeds of 76 fixed prompts; the comparisons with the
256 px model under [Results](#results) and in [docs/scaling](docs/scaling/README.md) are not picked.

Three stages, one page each:

1. **Pretraining** from scratch at 256 px on one GPU: [docs/pretraining](docs/pretraining/README.md), write-up
   [what actually mattered](https://huggingface.co/blog/ivanmikhnenkov/tinydit-text-to-image-from-scratch-one-gpu).
2. **Scaling** to 8 GPUs and 512 px: [docs/scaling](docs/scaling/README.md).
3. **RL post-training** (DGPO) on the 256 px model: [docs/rl](docs/rl/README.md).

🤗 Weights: [tinydit-512](https://huggingface.co/ivanmikhnenkov/tinydit-512) (current) and [tinydit-256](https://huggingface.co/ivanmikhnenkov/tinydit-256) (the base it was fine-tuned from) · 🌐 Author: [ivanmikhnenkov.com](https://ivanmikhnenkov.com)

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("ivanmikhnenkov/tinydit-512", trust_remote_code=True).to("cuda")
image = pipe("a lighthouse on a rocky coast at sunset", width=640, height=416).images[0]
```

`ivanmikhnenkov/tinydit-256` loads the same way for 256 px images (`width=320, height=208`). The transformer and
pipeline are custom code in `hub/`, hence `trust_remote_code`.

## Results

### Scaling: 512 px on 8 GPUs

The 256 px weights fine-tuned on 8× RTX 5090: 65k steps at batch 192, 12.6 epochs over one million images, 58% of
them with people; 6.2 hours of training, 647 img/s on eight cards (95% of eight times one card).

- **Scores** on 2,231 held-out photo and caption pairs, against the 256 px model enlarged 2× (lower is better):
  FD-DINOv2 −7.3% (people −8.7%), FID −10.1%.
- **Vote** with shuffled sides, one voter (me): shrunk to 256 px, the 512 px model won 17 to 6 on people and tied on
  the rest (6 to 7); at full size it won 42 to 4.
- **Where the gain came from:** 80% of the gain on full-size crops came in the first 3% of the run.

The trainer and its measured scaling, the ablations with their predictions, all scores and what did not improve:
[docs/scaling](docs/scaling/README.md).

![256 px model enlarged 2x next to the 512 px model](docs/scaling/before_after.jpg)

Left of each pair the 256 px model enlarged 2×, right the 512 px model; fixed prompts, first seed, nothing picked.
Readable text, clock faces and exact counts still fail. Faces are whole, but eyes, teeth and hands are often wrong:
four seeds of every hard prompt, for both models, are in [docs/scaling](docs/scaling/README.md#results).

The 512 px weights are for 512 px. Sampled at 256 px they score 23% worse on FD-DINOv2 than the 256 px model at its
own size and frame the image like a crop of a larger one; for 256 px images use `tinydit-256`.

### Pretraining at 256 px

400k steps, 24 epochs over 4.2M images, 3.5 days on one GPU. On its own held-out set: FID 27.0, FD-DINOv2 218,
object accuracy 90%. Sample grids, training dynamics and the sampler comparison:
[docs/pretraining](docs/pretraining/README.md). 🎨 [Demo of the 256 px model](https://huggingface.co/spaces/ivanmikhnenkov/tinydit),
release [`v1-pretrain`](https://github.com/ivanmikhnenkov/tinydit/releases/tag/v1-pretrain).

### RL post-training (DGPO)

On the 256 px model: alignment pass@1 0.81 → 0.85 under an independent judge, pass@64 unchanged:
RL concentrates the samples on what the base could already do. Numbers, figures, negative results and
commands in [docs/rl/README.md](docs/rl/README.md); code in `src/tinydit/rl/`, `scripts/rl/`, exercise in `exercises/dgpo/`.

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
Twenty real rows of every candidate were inspected before choosing (`scripts/hfpeek.py`,
`scripts/preview_gallery.py`; rejected sets and why in `notes/2026-09-02_dataset_research.md`).

| source | images | share of batches | long / short captions |
|---|---|---|---|
| Pexels: `bghira/photo-concept-bucket` (CDN, 640 px) + gated `animetimm/pexels-tagger-v0-w640-ws-full`, deduplicated by id | 2.8M | 60% | Qwen3-VL-30B (`zlab-princeton/i1-captions`) / CogVLM or first sentence |
| FLUX-Reason-6M, Aesthetics parts, clarity ≥ 9 and structure ≥ 9 | 1.2M | 25% | caption_detail / caption_entity |
| COCO 2017 train + GPT-4V captions (`laion/220k-GPT4Vision-captions-from-LIVIS`) | 118k | 15% | GPT-4V / the 5 human captions |

- **Buckets**: 256×256, 288×224, 224×288, 320×208, 208×320 (~256 tokens each). Real photos take the
  nearest shape (mean crop 3–5%); 4:3 and 3:4 frames go square half the time and FLUX squares are spread
  over all shapes, so no bucket is dominated by one source. Wider than 2:1 is dropped (~1%).
- **Captions per sample**: 50% long, 40% short, 10% empty.
- **Storage**: images are streamed, bucketed, encoded to a 64 KB latent and deleted; 4.1M images ≈ 265 GB.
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

## Run

Everything heavy lives under `out/` and is git-ignored; a clone plus the commands below reproduces the runs. Sources
for each decision are in `notes/`.

Everything runs in the Docker image (CUDA 12.8 for Blackwell, torch 2.11, a C compiler for compile).
The volume is mounted at the same path as on the host and commands run as the host user.

```bash
docker/run.sh build && docker/run.sh up
docker/run.sh exec 'python -m tinydit.ae'                                              # frozen AEs
docker/run.sh exec 'python -c "from tinydit import text; text.fetch(\"out/models/t5\")"'
docker/run.sh exec 'python scripts/fetch_metric_models.py'                             # CLIP, PickScore, HPSv2.1, DINOv2, Inception, Faster R-CNN

docker/run.sh exec 'python -m tinydit.ingest coco    --cache out/cache/run1'           # each source resumable, run in parallel
docker/run.sh exec 'python -m tinydit.ingest pexels  --cache out/cache/run1 --workers 64'
docker/run.sh exec 'python -m tinydit.ingest pexels2 --cache out/cache/run1'           # gated set: accept its terms on HF first
docker/run.sh exec 'python -m tinydit.ingest flux    --cache out/cache/run1 --target 1200000'
docker/run.sh exec 'python -m tinydit.ingest merge   --cache out/cache/run1 --remove-src'
docker/run.sh exec 'python -m tinydit.ingest check   --cache out/cache/run1'

docker/run.sh exec 'python -m tinydit.train --run run1 --cache out/cache/run1 --config run1'
cd .. && python3 -m http.server 7180 --bind 127.0.0.1        # http://localhost:7180/tinydit/dashboard.html?run=run1

docker/run.sh exec 'python -m tinydit.sample --ckpt out/runs/run1/ema_0100000.safetensors --sets NOVEL=prompts/novel.txt --out out/novel.png --shape 320x208'
```

`python -m tinydit.playground --run run1 --port 7181` (host venv, next to the trainer) serves
`playground.html` at http://localhost:7181/: generate from any prompt with the newest EMA snapshot, watch
the intermediate states and predictions along the sampling schedule, and inspect cross-attention per word
(including the learned null slots) and the register tokens, per block and per step.

The 512 px cache on one machine with N GPUs (each source split into N parts, decode in a process pool,
resumable, shards deleted after use); the gated Pexels tars go into `$SHARDS/pexels/` first:

```bash
MODELS=out/models SHARDS=out/shards scripts/ingest512.sh out/cache/c512 8      # then merge and check
python scripts/cache_samples.py --cache out/cache/c512 --n 300 --out out/viewer --models out/models
```

The launcher encodes with bf16 AE weights (`AE_DTYPE=bf16`): about twice as fast as fp32 weights under
autocast, with the same reconstruction PSNR (33.22 dB on 48 test images, latents within 0.85% rms). A stop
(SIGTERM or Ctrl-C) checkpoints every lane; the same command resumes. Training and scoring the 512 px stage:
[docs/scaling](docs/scaling/README.md#reproduce).

`scripts/launch_run1.sh` waits for the ingests, merges, checks and starts the run; `scripts/append_pexels2.sh`
adds a source that finished later (`merge --append`, whitening statistics untouched) and resumes from
`ckpt_last.pt`. Long jobs: `nohup docker/run.sh exec '...' > out/logs/<name>.log &`.
The HF token is read from `/home/ivan/volume/.tinydit_token` (`HF_TOKEN=...`, mode 0600), outside the repo.

## Layout

```
src/tinydit/   ae.py text.py model.py flow.py schedule.py data.py train.py sample.py metrics.py ingest.py rope.py playground.py
scripts/       hfpeek.py preview_gallery.py tfrecord_peek.py  (dataset survey)   bench_step.py   fetch_metric_models.py
               launch_run1.sh append_pexels2.sh
src/tinydit/rl/ train.py dgpo.py grpo.py rollout.py rewards.py reward_stage2.py judges.py   (RL post-training, see docs/rl/)
scripts/rl/    launch_stage2.sh passk.py prompt_band.py judge_evals.py sanity_checks.py summarize_run.py make_figures.py diagnostics*.sh
exercises/dgpo/ toy.py solution.py test_dgpo.py     prompts/rl_stage2/ train.json train_band.json eval.json
hub/           diffusers export of the Hub repos: transformer_tinydit.py pipeline_tinydit.py export.py parity.py model_card.md model_card_512.md
docker/        Dockerfile run.sh          prompts/novel.txt          dashboard.html          notes/          out/ (ignored)
512 px stage (docs/scaling/): scripts/ train512.sh ingest512.sh cache_samples.py box_setup.sh gpumon.py ddp_parity.py serve_runs.py   monitor.html
               scripts/ subset_fd.py baseline_up.py compare_up.py blind_sets.py prompt_sheets.py make_scaling_figures.py
               src/tinydit/evalckpt.py   prompts/film512.tsv sheets512.tsv   notes/RUNFILES.md
```

Host quirk: IPv6 is configured but unrouted, so Python networking on the host must force IPv4
(`scripts/hfpeek.py` does); inside the container it is not an issue.
