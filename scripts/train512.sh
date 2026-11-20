#!/usr/bin/env bash
# scripts/train512.sh [extra train.py args]: the 512 px stage, continued from the 256 px weights. Run from the repo root.
#
#   RUN=s512 bash scripts/train512.sh                                  # every GPU of the machine, DDP, 24 per GPU
#   NGPU=1 CUDA_VISIBLE_DEVICES=3 RUN=s512_ps05 bash scripts/train512.sh --pos-scale 0.5   # a one-GPU arm (gpumon: GPU 3 only)
#   RUN=s512 STEPS=60000 DECAY_START=50000 bash scripts/train512.sh    # resume with a linear decay to zero from 50k
#
# Restarts: the same command continues from out/runs/$RUN/ckpt_last.pt when it exists (--resume wins over --init), with
# the optimizer, EMA, step and image count; --steps and --decay-start come from this command, so a resume can change
# them. To stop, signal the ranks, not torchrun:
#   pkill -TERM -P $(pgrep -of "torchrun .*--run s512")        # one-GPU arm: pkill -TERM -f "tinydit.train --run s512_ps05"
# all ranks stop together within 10 steps, rank 0 writes ckpt_last.pt, torchrun exits 0. SIGTERM or Ctrl-C to torchrun
# does the same but torchrun (2.11) kills the ranks 30 s later, which a checkpoint written during a validation or a
# first compile of a bucket may not beat.
#
# Killing one rank by hand (kill -9 <pid of a rank>): the others fail in the next gradient all-reduce (gloo: at once,
# "Connection reset by peer"; nccl may block there until torchrun, which sees the dead worker, kills them 30 s later)
# and torchrun exits 1 (no restarts: --max-restarts 0). No checkpoint is written: the same command resumes from the
# last periodic one (every 2,500 steps, so at most that many steps are lost).
#
# Drills, appended to the command, and what they show in metrics.jsonl:
#   --drill same-seed       every rank draws rank 0's rows and noise: rank_loss equal on all ranks
#   --drill slow-data=MS    the loader sleeps MS per batch: rank_prep_ms ~MS, rank_ms.wait up on every rank, ips down
#   --drill slow-rank=R:MS  rank R sleeps MS before its forward: its rank_fwd_ms up by MS, fwd_bwd up on every rank
#
# Monitoring: scripts/gpumon.py writes out/runs/$RUN/gpu.jsonl while this runs (keys in notes/RUNFILES.md); USD_PER_HOUR,
# SINGLE_GPU_IPS and EXPECTED_IPS, when set, go into meta.json for the page that reads these files.
set -u
cd "$(dirname "$0")/.."
NGPU=${NGPU:-$(python -c "import torch; print(torch.cuda.device_count())")}   # the GPUs CUDA_VISIBLE_DEVICES leaves
RUN=${RUN:-s512}; CACHE=${CACHE:-out/cache/c512}; MODELS=${MODELS:-out/models}
INIT=${INIT:-$MODELS/tinydit256/model.safetensors}
BS=${BS:-24}; ACCUM=${ACCUM:-1}; LR=${LR:-1e-4}; WARMUP=${WARMUP:-1000}
STEPS=${STEPS:-100000}; DECAY_START=${DECAY_START:--1}           # -1: constant after warm-up; decay later by a resume
SHIFT=${SHIFT:-2.8}             # training shift: 2.8 as at 256 px, or 5.66 by flow.py's rule alpha = sqrt(latent values / 4096)
                                # SAMPLE_SHIFT (default: SHIFT) is the shift the filmstrip and the scored snapshots sample with
POS_SCALE=${POS_SCALE:-1.0}
export PYTHONPATH=src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TOKENIZERS_PARALLELISM=false
ARGS=(--run $RUN --cache $CACHE --models $MODELS --config run1 --init $INIT --resume out/runs/$RUN/ckpt_last.pt
      --bs $BS --accum $ACCUM --lr $LR --warmup $WARMUP --steps $STEPS --decay-start $DECAY_START --shift $SHIFT
      --pos-scale $POS_SCALE --log-every 20 --val-every 500 --film-every 1000 --health-every 100 --ckpt-every 2500
      --ema-snapshot-every 13000
      ${USD_PER_HOUR:+--usd-per-hour $USD_PER_HOUR} ${SINGLE_GPU_IPS:+--single-gpu-ips $SINGLE_GPU_IPS}
      ${EXPECTED_IPS:+--expected-ips $EXPECTED_IPS} ${SAMPLE_SHIFT:+--sample-shift $SAMPLE_SHIFT})
mkdir -p out/runs/$RUN
python scripts/gpumon.py out/runs/$RUN & MON=$!
trap 'kill $MON 2>/dev/null' EXIT
if [ "$NGPU" = 1 ]; then
  python -m tinydit.train "${ARGS[@]}" "$@" 2>&1 | tee -a out/runs/$RUN/train.log
else
  # "--" ends torchrun's own options: without it torch 2.11's torchrun rejects --run as an ambiguous prefix of its --run-path/--run_path
  torchrun --standalone --nproc-per-node $NGPU --max-restarts 0 -m -- tinydit.train "${ARGS[@]}" "$@" 2>&1 | tee -a out/runs/$RUN/train.log
fi
