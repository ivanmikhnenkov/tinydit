# Scaling: 8 GPUs and 512 px

How the current tinydit weights were made. The 210M-parameter model of the [main README](../../README.md), trained
from scratch at 256 px on one GPU, was moved to an 8-GPU trainer and fine-tuned to 512 px on one million new
images, 58% of them with people. Three goals: images at a quarter of a megapixel, better people, and the same
photographic look. One run, 20 Nov 2026.

| | |
|---|---|
| hardware | 8× RTX 5090 in one rented server; two such servers in turn, because the first lost a GPU |
| run | 65,000 steps × 192 images = 12.5M images (12.6 epochs), 6.2 hours of training; the first 8,210 steps on four cards per arm of a paired test |
| speed | 647 img/s on eight cards during the run; 662 img/s in the benchmark, 97% of eight times one card |
| start | the published 256 px weights (EMA, step 400k), fresh optimizer |
| scores against the 256 px model enlarged 2×, lower is better | FD-DINOv2 −7.3% (people −8.7%, no people −1.6%), FID −10.1% |
| the same on 224 px crops at full size | FD-DINOv2 −30.5% (people −29.5%, no people −17.0%), FID −36.7%; part of this is the blur of the enlargement |
| vote with shuffled sides, 64 pairs per pass, one voter (me) | shrunk to equal size: people 17 to 6 for the 512 px model, the rest 6 to 7. At full size 42 to 4, where blur gives the enlarged image away |

Weights: [huggingface.co/ivanmikhnenkov/tinydit-512](https://huggingface.co/ivanmikhnenkov/tinydit-512).

![samples of the 512 px model](showcase.jpg)

Thirteen samples of the 512 px model, picked by hand from four seeds of 76 fixed prompts (`prompts/sheets512.tsv`).
Each row is fitted to the figure's width, so samples are shown at 63% to 100% of their size. 50 Euler steps, CFG 4,
shift 2.8.

<details><summary>Prompts and seeds, left to right and top to bottom</summary>

1. seed 102, 512×512: A weathered wooden fishing boat painted in faded blue and white rests on a pebble beach at low tide. Coils of rope and two orange buoys lie beside it, and a low stone breakwater runs along the right edge of the frame under an overcast sky.
2. seed 102, 512×512: a black dog and a white dog sitting side by side on grass
3. seed 102, 512×512: a tropical beach with palm trees and turquoise water
4. seed 100, 416×640: A close-up portrait of an elderly fisherman with a weathered face and a grey beard, wearing a yellow raincoat, overcast light
5. seed 100, 512×512: a wooden sailboat on a calm lake
6. seed 100, 512×512: An elderly farmer in a straw hat and a checked shirt carries a wicker basket of freshly picked tomatoes through a vegetable garden, with rows of staked plants behind him and a red barn in the distance under bright midday sun.
7. seed 103, 512×512: a crowd of people at a concert
8. seed 103, 416×640: A studio portrait of a young woman with freckles and curly red hair, soft window light from the left, plain grey background
9. seed 100, 512×512: a mountain lake at sunrise with mist over the water
10. seed 102, 512×512: a grey tabby cat sitting on a windowsill
11. seed 103, 512×512: A golden retriever wearing sunglasses sitting on a yellow armchair
12. seed 103, 416×640: A man in a dark suit standing on a city street at night, neon signs behind him

</details>

Every other figure on this page follows a fixed rule, except the strip of checkpoints under
[What the long run bought](#what-the-long-run-bought), whose five prompts are picked as well.

![256 px model enlarged 2x next to the 512 px model](before_after.jpg)

The first 512×512 prompt of each prompt set, first seed, nothing picked (eight of the nine sets that have one; the
last is left out to fill the grid). Left of each pair the 256 px model enlarged 2× (bicubic), right the 512 px
model. Same sampler settings (`scripts/prompt_sheets.py`).

## What changed against the 256 px run

| | 256 px run | 512 px stage |
|---|---|---|
| shapes | 256×256, 288×224, 224×288, 320×208, 208×320 | the same doubled: 512×512 … 416×640, about 1,024 image tokens |
| data | 4.2M images, 3 sources | 1.0M images, 6 sources, 58% with people; 15% AI-generated, taken only where the caption names no person ([table](../../README.md#512-px-stage)) |
| batch | 256 on one GPU | 24 per GPU × 8 = 192, one gradient sync per step |
| learning rate | 2e-4, warm-up 2,000 steps, constant, linear decay to zero over the last 25% | 1e-4, warm-up 1,000 steps, constant to 10M images, linear decay to zero over the last 2.5M |
| long captions | cut at 128 tokens | whole sentences up to 128 tokens |
| RoPE positions | integer | integer: the token grid grows from 16×16 to 32×32 with the same spacing |
| unchanged | | model, loss, timestep shift 2.8, EMA 0.9999, caption shares (50% long, 40% short, 10% empty), autoencoder, text encoder, latent statistics |

## The 8-GPU trainer

`torchrun` starts one process per GPU (`scripts/train512.sh`, DDP in `src/tinydit/train.py`). Every process holds
the full model and runs forward and backward on its own 24 images; the gradients (840 MB in fp32) are averaged
across the eight cards during `backward()`, and every process takes the same AdamW step.

- **Per GPU: its own rows, noise and timesteps.** With the same seed everywhere the batch would be eight copies of
  24 images. One process alone logs, keeps the EMA and writes checkpoints.
- **Shared: the shape of each step.** All eight cards get the same aspect bucket, so no card waits for a longer
  sequence and each compiled graph is reused.
- **Why 24 per GPU.** 24 images use 25 GB of the card's 32 GB; 32 would need 31.9 GB. 8 × 24 = 192 needs no
  gradient accumulation.
- **Checked before the run.** Two processes give the same gradient as one process on the joined batch to 5e-9
  (`scripts/ddp_parity.py`, with the dispersive term off: that term compares images within one GPU's batch).

| | img/s | against 8 × one card |
|---|---|---|
| one RTX 5090, batch 24 | 84.9 | |
| eight, benchmark on synthetic data | 662 | 97% |
| eight, median over the 8-GPU part of the run, real data and live T5 | 647 | 95% |

One card drawing 512 W runs 90.7 img/s; the server that ran most of the run caps its cards at 420 W, hence 84.9.

**Same cards, three machines: 97%, 97% and 45%.** I ran the same trainer on one and on eight GPUs of three rented
8× 5090 servers before choosing. One card was equally fast on all three (85–91 img/s). Two servers scaled to 97%.
The third reached 45% (319 img/s): its gradient sync added 330 ms to every step, on PCIe 4 and a 2019 CPU.

**One failure.** The first 8,210 steps ran on the first server as a paired test of two training shifts (next
section): four cards per arm, two micro-batches of 24 per card and step, so the same batch of 192. When the run
moved to all eight, the server lost a GPU and never came back. The checkpoint had already been
copied off the machine, so the run continued on a second server from the same step. The 257 GB latent cache had
not, and rebuilding it took 1.1 hours. The other 56,790 steps ran there, with one planned restart at step 51,630
to bring the decay forward.

## Ablations before the run

Each arm starts from the 256 px weights and sees the same 250,000 images in the same order: 1,300 steps of batch
192 on one RTX PRO 6000 (four micro-batches of 48). Each arm changes one of the chosen settings (integer positions,
learning rate 1e-4, shift 2.8). I wrote a prediction before each arm. Validation loss is on 1,000 held-out rows
with fixed noise and timesteps.

| arm against the chosen settings, lower is better | validation loss | FD-DINOv2 | FID |
|---|---|---|---|
| same settings, another seed (the noise) | +0.04% | −0.7% | +0.6% |
| halved RoPE positions | +0.24% | −1.5% | +0.8% |
| training shift 5.66 | +0.20% | −2.1% | +0.5% |
| learning rate 2e-4 | +0.12% | +0.4% | +1.4% |
| learning rate 5e-5 | +0.03% | +0.5% | +0.7% |

- **Positions: predicted halved, integer won.** Integer positions keep the 256 px spacing, so the 32×32 grid
  reaches positions the model never saw; halved positions squeeze the 32×32 grid into the old 16×16 range. Without
  training the two fail in opposite ways: integer keeps the texture and draws the subject twice, halved keeps the
  layout and smears the texture. I expected layout to be the slow thing to learn and halved to end at least 1%
  lower. Integer was 0.24% lower instead, six times the difference between two seeds, and both failures were gone
  after 125,000 images. The image scores do not settle it (halved is 1.5% better on FD-DINOv2 and 0.8% worse on
  FID), so the choice rests on the validation loss.
- **Training shift: mixed.** Shift 5.66 was 0.20% worse on validation loss, in the middle and low-noise bins, and 2%
  better on FD-DINOv2. A paired test at the start of the run (two 4-GPU arms, scored at step 4,000) put 5.66 ahead by 0.3%
  on people FD-DINOv2, under the 1% the rule written beforehand asked for, so 2.8 stayed.
- **Learning rate: predicted 2e-4 faster, it was not.** It led for the first 100 steps and ended 0.12% behind.
  5e-5 started slower and only caught up.
- **Sampling shift.** The 2.8 arm and the 5.66 arm both score 1–2% better on FD-DINOv2 and FID when sampled with
  shift 2.8 than with 5.66.

## Results

2,231 held-out pairs of a photo and the image generated from its caption (1,124 with people, 1,107 without), in
all five shapes. EMA weights, 20 Euler steps, CFG 4, shift 2.8. FD-DINOv2 is the Fréchet distance between DINOv2
features of the generated images and of the photos, FID the same on Inception features; lower is better. Two
seeds differ by about 1% on these scores. They are not comparable with published FID.

**The baseline.** Sampling the 256 px weights at 512 px is not a fair "before": they never trained at that size.
The fair one is the 256 px model at its own size, enlarged 2× (bicubic) to the reference's shape
(`scripts/baseline_up.py`).

| | FD-DINOv2, people | FD-DINOv2, no people | FD-DINOv2 | FID |
|---|---|---|---|---|
| 256 px weights sampled at 512 px | 577.4 | 589.6 | 383.1 | 40.42 |
| 256 px weights at 256 px, enlarged 2× | 437.6 | 457.5 | 262.7 | 35.64 |
| 512 px model | 399.6 | 450.2 | 243.5 | 32.05 |
| 512 px model against the enlarged baseline | −8.7% | −1.6% | −7.3% | −10.1% |

Both scores shrink every image to 224 or 299 px before they look at it, so most of what 512 px adds is gone.
The same scores on four 224 px crops per image at full size, the same boxes in the image and in its reference
(`scripts/compare_up.py`):

| on crops | FD-DINOv2, people | FD-DINOv2, no people | FD-DINOv2 | FID |
|---|---|---|---|---|
| 256 px weights at 256 px, enlarged 2× | 264.5 | 274.0 | 191.4 | 20.30 |
| 512 px model | 186.4 | 227.3 | 133.0 | 12.84 |
| difference | −29.5% | −17.0% | −30.5% | −36.7% |
| the references themselves, shrunk and enlarged back | 46.3 | 34.0 | 29.5 | 10.14 |

The last row is what bicubic blur alone costs: part of the crop gain is sharpness as such.

**A vote with shuffled sides.** I voted on 128 held-out pairs that no earlier figure had used, drawn with a fixed
seed, 64 per pass: caption shown, sides shuffled, no labels, "tie" allowed, the key kept out of the page until the
end (`scripts/blind_sets.py`). The first pass is on content, with the 512 px image shrunk to the 256 px one's size.
The second is overall at full size; there the enlarged image is recognisable by its blur, so that pass is not
blind in effect.

| | 512 px wins | ties | 256 px wins | sign test, two-sided |
|---|---|---|---|---|
| equal size, people | 17 | 9 | 6 | p = 0.035 |
| equal size, no people | 6 | 19 | 7 | p = 1.0 |
| full size, people | 22 | 8 | 2 | p = 0.00004 |
| full size, no people | 20 | 10 | 2 | p = 0.0001 |

At full size the 512 px model is the one to use. At equal size the vote and the whole-image scores say the same
thing: people got better, the rest did not.

![eight held-out captions drawn at random](heldout_pairs.jpg)

Eight held-out captions drawn at random (four with people), left the enlarged 256 px image, right the 512 px one.

![portrait and full-body prompts](people.jpg)

The portrait and full-body prompts of the fixed set, first seed. Faces went from broken to whole; eyes, teeth,
hands and limbs are still often wrong.

![hard prompts, four seeds each](hard.jpg)

Eight hard prompts, four seeds each, nothing picked. In the 512 px samples the sign's text and the clock's time are
wrong in all four, the cube order is right in two of four and the bird count runs from 6 to 10. The crowd, the hand
with a cup and the cat on a skateboard come out in all four.

**The 512 px weights at 256 px.** The fine-tune moved the model to the new size; it did not add one. Sampled at half
of each shape and enlarged like the baseline, the 512 px weights score FD-DINOv2 324.1 (people 494.7, no people
545.6) and FID 38.81, against 262.7 (437.6, 457.5) and 35.64 for the 256 px model: 23% and 9% worse. Their 256 px
images are framed like a crop of a larger picture. For 256 px images the 256 px weights remain the ones to use.

## What the long run bought

| images seen | FD-DINOv2, people | FD-DINOv2, no people | FD-DINOv2 | FID | crop FD-DINOv2 | crop FID |
|---|---|---|---|---|---|---|
| 256 px weights at 256 px, enlarged 2× | 437.6 | 457.5 | 262.7 | 35.64 | 191.4 | 20.30 |
| 0.38M | 419.0 | 463.9 | 256.2 | 31.98 | 144.6 | 12.83 |
| 2.5M | 408.0 | 454.7 | 248.0 | 32.15 | | |
| 5.0M | 405.2 | 452.1 | 246.2 | 32.25 | | |
| 7.5M | 402.5 | 450.4 | 244.1 | 32.04 | | |
| 10.0M, decay starts | 401.7 | 449.8 | 244.1 | 32.05 | | |
| 12.5M | 399.6 | 450.2 | 243.5 | 32.05 | 133.0 | 12.84 |

After 0.38M images, 3% of the run, the model was already 10% ahead of the baseline on FID and 4% ahead on people
FD-DINOv2, and it had 80% of its final gain on crop FD-DINOv2. FID never moved again, on whole images or on crops.
The other 97% of the run lowered crop FD-DINOv2 by a further 8% and whole-image FD-DINOv2 by 5%. People went from
4% to 9% ahead of the baseline, and the last 2.5M images moved that score by 0.5%.

![the same prompts and seeds at five checkpoints of the run](evolution.jpg)

Five of the 32 prompts the trainer samples during the run (`prompts/film512.tsv`), picked by eye, with the same seeds
at every checkpoint (EMA weights, 20 steps). Step 0 is the 256 px weights sampled at 512 px, which draw the subject
twice. That is gone within the first 1,000 steps. One sample still changes late: the retriever loses its sunglasses
in the first steps and has them back for good only from step 7,000.

The stop rule was written before the run: 12.5M images at a constant learning rate, then continue only while people
FD-DINOv2 improves 3% per 2.5M images, up to 30M in all, then the decay. I predicted 3–6% per 2.5M images. It was
0.7% at 5M and again at 7.5M, so the decay started one check early, at 10M, and the run ended at 12.5M.

What limits it is not known. It is not memorising: the loss on training rows and on held-out rows stays within
0.4% of each other at every snapshot, and the gap does not grow. What is left is the model's size, one million
images, the frozen flan-t5-base text encoder, or scores that cannot see what still improves. Next time I would
stop this stage after 2–3M images and put the rest of the compute into what the plateau points at: a larger model
or more data, with the crop scores in the stop rule.

## What this does not show

- **Resolution against data.** The run changed the resolution and the data together, and the model also saw
  12.5M more images. Which of these improved people is not separated; the control is the same images at 256 px.
- **One seed** for every score, 1,124 people pairs, one voter. The full-size vote is not blind in effect: bicubic
  blur gives the enlarged image away.
- **Bicubic is the weakest baseline upscaler;** a learned one would narrow the full-size gap.
- **Realism was a data choice, not a measured result:** 85% real photographs, and generated images only where the
  caption names no person. That filter reads captions; the images were not checked.

## Reproduce

```bash
MODELS=out/models SHARDS=out/shards scripts/ingest512.sh out/cache/c512 8                 # the 1M-image latent cache
RUN=s512 STEPS=65000 DECAY_START=52000 bash scripts/train512.sh --ema-snapshot-every 6500 # every GPU of the machine
python -m tinydit.evalckpt --ckpt out/runs/s512/ema_0065000.safetensors --cache out/cache/c512
python scripts/subset_fd.py   --ckpt out/runs/s512/ema_0065000.safetensors --cache out/cache/c512
python scripts/baseline_up.py --ckpt out/models/tinydit256/model.safetensors --run-dir out/runs/s512 \
    --cache out/cache/c512 --out out/runs/s512_base --final out/runs/s512/ema_0065000.safetensors
python scripts/compare_up.py  --base out/runs/s512_base --run-dir out/runs/s512 --cache out/cache/c512 \
    --final out/runs/s512/ema_0065000.safetensors
python scripts/baseline_up.py --ckpt out/runs/s512/ema_0065000.safetensors --run-dir out/runs/s512 \
    --cache out/cache/c512 --out out/runs/s512_at256                                      # the 512 px weights at 256 px
python scripts/make_evolution.py out/runs/s512 docs/scaling                               # the strip of checkpoints
python scripts/serve_runs.py                                                              # monitor.html?run=s512
```

The 0.38M row comes from an extra snapshot at step 2,000 (`--ema-snapshot-every 2000` for the first steps). The run
directory's files and their keys: `notes/RUNFILES.md`. The live page for a multi-GPU run is `monitor.html`.

The cache build splits each source into one part per GPU, decodes in a process pool and deletes shards after use; a
stop (SIGTERM or Ctrl-C) checkpoints every lane and the same command resumes. The gated Pexels tars go into
`$SHARDS/pexels/` first. It encodes with bf16 AE weights (`AE_DTYPE=bf16`): about twice as fast as fp32 weights under
autocast, with the same reconstruction PSNR (33.22 dB on 48 test images, latents within 0.85% rms).
`python scripts/cache_samples.py --cache out/cache/c512 --n 300 --out out/viewer --models out/models` decodes 300
training rows in the training mix, to look at what the model trains on.
