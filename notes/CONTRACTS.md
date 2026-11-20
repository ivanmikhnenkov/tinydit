# Interfaces shared between ingest, training and dashboard (run 1)

## Cache layout: `out/cache/<name>/`  (name = `run1`, smoke tests use `smoke`)
```
meta.json               {"ae":"flux2","latent_ch":32,
                         "buckets":{"1_1":[256,256],"4_3":[288,224],"3_4":[224,288],"3_2":[320,208],"2_3":[208,320]},   # [W,H] pixels
                         "sources":["coco","pexels","flux"]}
stats.json              {"mean":[32 floats],"std":[32 floats]}      per-channel latent whitening over all buckets (computed at the end; ingest may refresh it)
<bucket>/lat.npy        float16 npy memmap (capacity, 32, H/8, W/8); valid rows = number of lines in rows.jsonl (extra rows are zeros)
<bucket>/rows.jsonl     one JSON object per latent row, same order as lat.npy:
                          {"src":"coco|pexels|flux", "id":"<source id>", "long":[str,...], "short":[str,...],
                           "crop":0.0-0.36 (fraction of the long side removed), "w":orig_w, "h":orig_h, "val":true|false}
                          `long` = detailed captions (any one may be used), `short` = short captions (any one may be used); both non-empty lists.
<bucket>/val_images.npy uint8 (n_val, 3, H, W) pixels of the rows flagged val, in the order they appear in rows.jsonl (for FID references)
progress.json           ingest bookkeeping (per source), free-form
```
Bucket assignment (real = coco, pexels; synthetic = flux), aspect a = w/h, crop(b) = 1 - min(a, a_b)/max(a, a_b):
- drop if a > 2.0 or a < 0.5
- real: nearest bucket by crop; if crop(1_1) <= 0.30 (i.e. 4:3 / 3:4 frames) route to 1_1 with probability 0.5
- flux (all 1024x1024): 1_1 with p = 0.45, else one of the other four uniformly (crop 22% for 4:3/3:4, 35% for 3:2/2:3)
- resize so the image covers the bucket, centre-crop the residual, LANCZOS. Encode with FLUX.2 AE posterior mean, store fp16.
- caption rule for flux: long = caption_detail unless crop > 0.20, then caption_entity; short = caption_entity. coco: long = GPT-4V caption(s), short = the 5 human captions. pexels: long = i1 Qwen3-VL captions (join by Pexels id), short = cogvlm_caption; if the join misses, long = short.
- pexels2 (the gated `animetimm/pexels-tagger-v0-w640-ws-full` tars, 2.8M at 640 px): ids already in photo-concept-bucket are skipped; long = i1 Qwen3-VL captions by Pexels id, short = first sentence of one of them; rows without an i1 caption are skipped; `src` is "pexels" so it shares that source weight.
- val: the first 1000 successfully ingested rows of each source are flagged val (spread over buckets naturally). Never train on val rows.

## 512 px cache (`ingest ... --res 512`)
Same layout and row keys as above, plus:
```
meta.json               + "res": 512, "buckets": {"1_1":[512,512],"4_3":[576,448],"3_4":[448,576],"3_2":[640,416],"2_3":[416,640]},
                          "weights": {"pexels":0.37,"megalith":0.18,"ccby":0.18,"openimages":0.09,"coco":0.03,"flux":0.15},
                          "val_per_source": 500, "latent_mean"/"latent_std": [32] measured on this cache (information only),
                          "latent_vs_stats": how far they are from stats.json, "stats_file_sha256", "ingest": per-source counts
stats.json              byte copy of the pretrained 256 px model's stats.json (the fine-tune keeps its whitening)
rows.jsonl              + "long_tok": [[int,...], ...] aligned with "long": per caption, the flan-t5-base token count of each
                          sentence (text.sentence_tokens(tok, text.split_sentences(caption)), no EOS)
                        + "ppl": true|false  people rule (a person word in the first two sentences of long[0], negations
                          removed); always false for flux. src is one of pexels, megalith, ccby, openimages, coco, flux.
```
- Buckets: the 256 rule on the same aspect ratios; an image may be upscaled at most 1.08x to cover its bucket, else the other
  buckets with crop <= 0.36 are tried by increasing crop, else it is dropped (counted as `small` in meta.json "ingest").
- val: the first 500 rows of each source (split evenly over parts when ingested in parts).
- Encode: FLUX.2 AE posterior mean, stored fp16; `scripts/ingest512.sh` runs the AE with bf16 weights (`--ae-dtype bf16`,
  progress.json records it per source).

## Training sampling
Source weights w = {pexels: .60, flux: .25, coco: .15}. Draw a bucket b with P(b) = sum_s w_s P(b|s) (P(b|s) from row counts); within the batch draw each row's source with P(s|b) proportional to w_s P(b|s), then a uniform non-val row of that source in that bucket.
Caption per row: 10% empty, 50% random `long` (T5, max 128 tokens), 40% random `short` (max 48 tokens); long and short encoded as separate sub-batches padded to their own longest.

## metrics.jsonl keys (train.py writes, dashboard.html reads)
(run 1 at 256 px. The trainer now writes the run files in RUNFILES.md; the cache may also carry `res`, `weights` in meta.json and `long_tok`, `ppl` per row.)
Every log interval: step, loss, loss_mse, loss_cos, loss_disp, lr, gnorm, ips, secs, bucket ("1_1"...), tokens
Every val interval: step, val_loss, val_loss_coco, val_loss_pexels, val_loss_flux
Every sample interval: step, sample="samples/<step>.png"
Every eval interval: step, eval="evals/<step>.png", clip_unseen, clip_novel, pickscore_unseen, pickscore_novel, hpsv2_unseen, hpsv2_novel, fid, fd_dino, obj_acc
Prompt sets: UNSEEN = captions of val rows (never trained on), NOVEL = out/prompts_novel.txt (hand-written).
Sample grids show all five bucket shapes.

## RL runs: `out/runs/rl_*` (tinydit.rl.train writes, rl_dashboard.html reads)
```
meta.json               {"rl":true, "alg":"grpo|dgpo", "objective":"compress|incompress", "config":{...}, "prompts":[16 fixed eval prompts], "params_m"}
metrics.jsonl           every round: round, samples, gpu_hours, wall_hours, loss, kb, kb_std, reward, group_std, adv_abs, gnorm, lr,
                          t_rollout, t_reward, t_update, sps          (gpu_hours = CUDA-synchronised train time / 3600, evaluation excluded)
                          grpo adds loss_pol, ratio, clipfrac, kl;  dgpo adds loss_pref, w, margin, delta, dsm, clipfrac, kl, w_std, w_lo, w_hi (per-group gate spread, fraction of groups with gate < 0.1 and > 0.9)
                        every eval: round, samples, gpu_hours, wall_hours, eval=true, eval_kb, eval_kb_std, eval_reward, eval_clip, eval_pickscore, eval_secs
evals/index.json        the eval rows plus "file":"evals/<round>.png" (first 16 prompts, seed 0, 20-step ODE, 8 per row)
ckpt_last.pt            fp32 policy + optimizer + state (resume with --resume); policy_final.safetensors (bf16) marks a finished run
```

## 512 px runs: `out/runs/<run>/` (the trainer writes, monitor.html reads)

Run directory: `out/runs/<run>/`. Everything is append-only JSON lines or small JSON files, so a static page can poll them.

### meta.json (written at start, rewritten on resume)
`run`, `config` (all trainer arguments), `params_m`, `buckets` {name: [W, H]}, `world` (ranks), `bs` (per GPU), `accum`,
`global_bs`, `steps`, `usd_per_hour` (from `--usd-per-hour`, may be null), `single_gpu_ips` (from `--single-gpu-ips`, may be
null), `expected_ips` (may be null), `started` (unix seconds), `weights` {source: configured share}, `p_long`, `cfg_drop`.

### metrics.jsonl (one object per line, always with `step`; a line carries one or more of these groups)
- train, every `--log-every` steps: `loss`, `loss_mse`, `loss_cos`, `loss_disp`, `gnorm` (before clipping, mean of the
  window), `clip_frac` (share of the window's steps that were clipped), `lr`, `ips` (images/s over the window), `secs`
  (since start), `seen` (images since step 0), `bucket`, `loss_t` (10 numbers: mean MSE of the window's samples with t in
  [0,0.1), [0.1,0.2) ... ; null for an empty bin; t = 0 is noise, t = 1 is data),
  `rank_ms`: {"wait": [...], "text": [...], "fwd_bwd": [...], "opt": [...]} one entry per rank, milliseconds per step,
  `data`: {"src": {source: share}, "bucket": {name: share}, "mode": {"empty": s, "short": s, "long": s}, "tok": mean
  caption tokens, "ppl": share of rows flagged as people} over the window (rank 0's batches are enough).
- validation, every `--val-every` steps: `val`: {"ema": V, "raw": V} with V = {"loss": mean, "t": [10 bins as above],
  "src": {source: loss}, "ppl": loss on people rows, "noppl": loss on the others}. The validation uses a fixed subset
  of held-out rows with noise and timesteps that are a deterministic function of the row (timesteps stratified
  uniformly over [0,1]), so two runs and two steps are compared on identical inputs.
- health, every `--health-every` steps: `health`: {group: {"gnorm": x, "upd": mean |update| / |weight| of the last
  step, "dist": |w - w_init| / |w_init|}} for groups `patchify`, `self_attn`, `cross_attn`, `mlp`, `mod`, `tokens`
  (registers and null slots), `out`.
- events: `event`: "start" | "resume" | "checkpoint" | "ema_snapshot" | "film" | "stop", plus `file` where it applies.

### gpu.jsonl (scripts/gpumon.py, about one line per GPU per second, plus one host line per second)
GPU line: `t` (unix seconds), `gpu` (index), `util` (%), `mem` and `mem_total` (MiB), `power` and `power_limit` (W),
`temp` (C), `clock` (MHz), `throttle` (string of active throttle reasons, "" if none), `pcie_tx` and `pcie_rx` (MB/s,
null if unavailable), `pcie_gen`, `pcie_width`.
Host line: `t`, `host`: {"load1", "cpus", "ram_used_gb", "ram_total_gb", "page_cache_gb", "disk_read_mb_s"}.

### film/ (the fixed-prompt, fixed-seed filmstrip)
`film/index.json`: {"prompts": [{"i", "cat", "w", "h", "seed", "text"}], "steps": [0, 100, ...], "sampler": {"steps",
"cfg", "shift", "pos_scale"}}; images at `film/<step>/<i>.jpg` (EMA weights; step 0 is sampled before the first
update). Prompts come from `prompts/film512.tsv` (category, WxH, seed, prompt).

### scores.jsonl (written by the snapshot scorer, possibly on another machine and copied in)
One object per scored snapshot: `step`, `seen`, `fid`, `fd_dino`, `fid_ppl`, `fd_dino_ppl` (people rows only), `clip`,
`pickscore`, `hps`, `obj_acc`, `person_rate` (share of people captions whose image has a detected person), and optional
further keys; the page plots every numeric key it finds.
