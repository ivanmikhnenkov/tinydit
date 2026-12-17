# 256 px pretraining

The base model of [tinydit](../../README.md), trained from scratch: 400k steps, 24 epochs over 4.2M images, 3.5 days
on one GPU. Final EMA weights, fixed seeds, no cherry-picking within a set. Grids sampled with 50 steps, CFG 4,
shift 2.8; metrics measured with the 20-step training sampler. The model, the objective, the data and the commands
are in the main README; the 512 px fine-tune of these weights is in [docs/scaling](../scaling/README.md).

**Objects and animals.** Short COCO-style prompts.

![objects](../grid_objects.jpg)

**Scenes.**

![scenes](../grid_scenes.jpg)

**Composition: colours, counts, relations.** Counting slips: "two apples and one pear" became two and two.

![composition](../grid_composition.jpg)

**Lighting and style words.**

![style](../grid_style.jpg)

**Long captions** in the style of the training data (60–90 words, up to 128 T5 tokens).

![long captions](../grid_long.jpg)

**Aspect ratios.** One prompt and seed in the five training shapes, plus an untrained 448×256 frame.

![aspect ratios](../grid_aspect.jpg)

**Hard prompts**, one seed each. The sign's text and the clock's time are wrong and the close face is distorted. The
crowd, the cup, the cube order, the bird count and the cat on a skateboard come out right here; four seeds of each,
for this model and the 512 px one, are in [docs/scaling](../scaling/README.md#results).

![failure cases](../grid_failures.jpg)

## Dynamics

Held-out metrics every 10k steps; the vertical line marks the start of the learning-rate decay at 300k.

![metrics](../metrics.png)

| step | FID | FD-DINOv2 | object acc. | CLIP held-out / novel | PickScore held-out / novel | HPSv2.1 held-out / novel |
|---|---|---|---|---|---|---|
| 10k | 33.7 | 570 | 65% | 0.300 / 0.333 | 19.5 / 20.2 | 0.199 / 0.213 |
| 50k | 29.1 | 324 | 83% | 0.322 / 0.349 | 20.3 / 21.6 | 0.231 / 0.251 |
| 100k | 28.1 | 274 | 88% | 0.323 / 0.359 | 20.6 / 22.0 | 0.238 / 0.264 |
| 200k | 27.5 | 244 | 90% | 0.319 / 0.359 | 20.8 / 22.3 | 0.248 / 0.272 |
| 300k | 27.1 | 229 | 92% | 0.322 / 0.361 | 20.8 / 22.5 | 0.251 / 0.276 |
| 400k | 27.0 | 218 | 90% | 0.322 / 0.361 | 20.9 / 22.6 | 0.254 / 0.277 |

- Layout and objects are learned in the first 10k steps; realism and preference keep improving to the end,
  FID and object accuracy saturate around 300k. The learning-rate decay over the last 100k steps added 5%
  on FD-DINOv2 and the run's best preference scores.
- The flow-matching loss barely moves (0.805 → 0.754) because most of it is irreducible target variance;
  training and held-out loss stayed equal, so nothing was memorised.
- Short hand-written prompts score higher than long held-out captions on every preference metric.

**The same prompt over training**, EMA snapshots, same seed:

![progress](../progress.jpg)

**How one sample happens.** The shifted schedule spends 15 of 20 steps below t = 0.5; the prediction
(bottom row) has the layout after 3 steps and only sharpens afterwards.

![trajectory](../trajectory.jpg)

**Inference settings**, same prompt and seed; measured on the 2,456 held-out prompts:

| sampler | FID | FD-DINOv2 | PickScore | HPSv2.1 | time per image |
|---|---|---|---|---|---|
| 8 steps, shift 2.8 | 28.4 | 234 | 20.81 | 0.243 | 0.4× |
| 20 steps, shift 2.8 (training setting, used for all metrics) | 27.0 | 218 | 20.84 | 0.247 | 1× |
| 50 steps, shift 2.8 (used for the figures) | 26.6 | 216 | 20.82 | 0.247 | 2.5× |
| 20 steps, no shift | 27.3 | 228 | 20.76 | 0.243 | 1× |

The training-time shift is worth more than doubling the step count.

![sampling settings](../grid_sampling.jpg)

Final validation loss 0.754 (train/held-out gap zero throughout). Weights: `out/runs/run1/ema_0400000.safetensors`
(bf16 EMA, 418 MB) plus 39 earlier EMA snapshots every 10k steps and the fp32 resume checkpoint. The
playground (`tinydit.playground`) serves these weights for interactive prompts, trajectories and attention maps.

## Reproduce

The commands run in the Docker image (CUDA 12.8 for Blackwell, torch 2.11, a C compiler for `torch.compile`), with the
volume mounted at its host path and commands run as the host user. Heavy files go under `out/`, which is git-ignored;
the sources for each decision are in `notes/`.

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

`scripts/launch_run1.sh` waits for the ingests, merges, checks and starts the run; `scripts/append_pexels2.sh`
adds a source that finished later (`merge --append`, whitening statistics untouched) and resumes from
`ckpt_last.pt`. Long jobs: `nohup docker/run.sh exec '...' > out/logs/<name>.log &`.
The HF token is read from a `.tinydit_token` file in the volume (`HF_TOKEN=...`, mode 0600), outside the repo.
