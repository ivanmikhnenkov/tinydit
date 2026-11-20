# Files a 512 px training run writes (contract between the trainer and the monitoring page)

Run directory: `out/runs/<run>/`. Everything is append-only JSON lines or small JSON files, so a static page can poll them.

## meta.json (written at start, rewritten on resume)
`run`, `config` (all trainer arguments), `params_m`, `buckets` {name: [W, H]}, `world` (ranks), `bs` (per GPU), `accum`,
`global_bs`, `steps`, `usd_per_hour` (from `--usd-per-hour`, may be null), `single_gpu_ips` (from `--single-gpu-ips`, may be
null), `expected_ips` (may be null), `started` (unix seconds), `weights` {source: configured share}, `p_long`, `cfg_drop`.

## metrics.jsonl (one object per line, always with `step`; a line carries one or more of these groups)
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

## gpu.jsonl (scripts/gpumon.py, about one line per GPU per second, plus one host line per second)
GPU line: `t` (unix seconds), `gpu` (index), `util` (%), `mem` and `mem_total` (MiB), `power` and `power_limit` (W),
`temp` (C), `clock` (MHz), `throttle` (string of active throttle reasons, "" if none), `pcie_tx` and `pcie_rx` (MB/s,
null if unavailable), `pcie_gen`, `pcie_width`.
Host line: `t`, `host`: {"load1", "cpus", "ram_used_gb", "ram_total_gb", "page_cache_gb", "disk_read_mb_s"}.

## film/ (the fixed-prompt, fixed-seed filmstrip)
`film/index.json`: {"prompts": [{"i", "cat", "w", "h", "seed", "text"}], "steps": [0, 100, ...], "sampler": {"steps",
"cfg", "shift", "pos_scale"}}; images at `film/<step>/<i>.jpg` (EMA weights; step 0 is sampled before the first
update). Prompts come from `prompts/film512.tsv` (category, WxH, seed, prompt).

## scores.jsonl (written by the snapshot scorer, possibly on another machine and copied in)
One object per scored snapshot: `step`, `seen`, `fid`, `fd_dino`, `fid_ppl`, `fd_dino_ppl` (people rows only), `clip`,
`pickscore`, `hps`, `obj_acc`, `person_rate` (share of people captions whose image has a detected person), and optional
further keys; the page plots every numeric key it finds. `n` holds the number of images behind each group of scores
(`fid`: generated = reference images, `ppl`: the people rows among them, `obj`: object prompts, `unseen`: held-out
captions, `novel`: hand-written prompts); the page quotes them in each score's explanation.

## Further keys train.py writes (beyond the above)
- meta.json: `res` (side of the square bucket).
- `val_set.json`: the fixed-input validation rows (bucket, row, caption, noise seed, t), frozen at the first start so a
  resume scores the same inputs even if rows were added to the cache.
- train lines: `rank_fwd_ms` (forward alone, per rank: a rank's own compute; `fwd_bwd` minus it is the backward with the
  gradient all-reduce, where the other ranks wait for a slow one), `rank_prep_ms` (the loader thread's time for its last
  batch), `rank_mem_gb` (peak allocated memory), `rank_loss` (each rank's mean loss over the window), `rank_bucket`
  (only when ranks ran different buckets, which must not happen).
- events: `stop` carries `"done": true` at the end of the run.
- `secs` counts training wall time and goes on across a resume (the checkpoint carries it); time between a stop and its
  resume is not counted.
