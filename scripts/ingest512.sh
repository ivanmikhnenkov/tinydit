#!/usr/bin/env bash
# The 512 px latent cache on one machine: every source split into <ngpu> parts, part i on cuda:i; each GPU
# lane runs its part of every source in turn, then merge and check.
#
#   scripts/ingest512.sh <cache_dir> <ngpu> [scale]
#
# scale multiplies every row target (1 = the full mix: pexels 370k, megalith 180k, ccby 180k, openimages 90k,
# coco 30k, flux 150k). Rerun the same command to resume after a stop: finished parts are skipped, the
# others continue from their last checkpoint. Environment:
#   PYTHON   interpreter (default python)            MODELS  flux2/, t5/, tinydit256/stats.json (default out/models)
#   SHARDS   local shard dirs: $SHARDS/pexels/*.tar, the gated Pexels tars, must be there before the start
#            (default <cache_dir>/_shards)
#   WORKERS  decode processes per lane (default (cores - 2 per GPU) / ngpu)    BATCH  AE batch (default 16)
#   PREFETCH shards downloaded ahead per lane (default 3)                     SOURCES  subset, in this order
#   AUX      caption and metadata files shared by the lanes (default <cache_dir>/_aux)
#   AE_DTYPE bf16 (default: bf16 AE weights, ~1.9x faster; reconstruction PSNR equal to fp32 within 0.03 dB)
#            or fp32 (fp32 weights under bf16 autocast, the 256 px run's encode)
#   STATS    the pretrained model's stats.json, copied as the cache's stats.json (default $MODELS/tinydit256/stats.json)
#   TINYDIT_CURL_OPTS  extra curl options (e.g. -4)
set -uo pipefail
CACHE=${1:?usage: ingest512.sh <cache_dir> <ngpu> [scale]}; NGPU=${2:?usage: ingest512.sh <cache_dir> <ngpu> [scale]}
SCALE=${3:-1}
CACHE=$(realpath -m "$CACHE")
MODELS=$(realpath -m "${MODELS:-out/models}")
STATS=$(realpath -m "${STATS:-$MODELS/tinydit256/stats.json}")
SHARDS=$(realpath -m "${SHARDS:-$CACHE/_shards}")
[ -n "${AUX:-}" ] && AUX=$(realpath -m "$AUX")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python}
WORKERS=${WORKERS:-$(( ($(nproc) - 2 * NGPU) / NGPU ))}
BATCH=${BATCH:-16}
AE_DTYPE=${AE_DTYPE:-bf16}
PREFETCH=${PREFETCH:-3}
AUX=${AUX:-$CACHE/_aux}
SOURCES=${SOURCES:-"pexels megalith ccby openimages coco flux"}
declare -A T=([pexels]=370000 [megalith]=180000 [ccby]=180000 [openimages]=90000 [coco]=30000 [flux]=150000)
mkdir -p "$CACHE/logs"
[ -f "$STATS" ] || { echo "no $STATS (the pretrained model's stats.json)"; exit 1; }
if [[ " $SOURCES " == *" pexels "* ]]; then
  n=$(ls "$SHARDS/pexels/"*.tar 2>/dev/null | wc -l)
  [ "$n" -ge "$NGPU" ] || { echo "$SHARDS/pexels holds $n tars: relay the Pexels tars first (at least one per GPU)"; exit 1; }
fi

lane() {
  local i=$1 s tgt extra rc
  for s in $SOURCES; do
    tgt=$(awk -v t="${T[$s]}" -v k="$SCALE" 'BEGIN { printf "%d", t * k + 0.5 }')
    extra=(); [ "$s" = pexels ] && extra=(--shards-dir "$SHARDS/pexels")
    echo "$(date -u +%H:%M:%S) lane $i: $s target $tgt" >> "$CACHE/logs/lanes.log"
    "$PY" -m tinydit.ingest "$s" --res 512 --cache "$CACHE" --part "$i/$NGPU" --device "cuda:$i" --target "$tgt" \
      --workers "$WORKERS" --batch "$BATCH" --ae-dtype "$AE_DTYPE" --prefetch "$PREFETCH" --models "$MODELS" --aux "$AUX" "${extra[@]}" \
      >> "$CACHE/logs/${s}_p$i.log" 2>&1 || { rc=$?; echo "$(date -u +%H:%M:%S) lane $i: $s stopped (exit $rc)" >> "$CACHE/logs/lanes.log"; return 1; }
  done
}

if [ -f "$CACHE/meta.json" ]; then   # merged already: only the check
  "$PY" -m tinydit.ingest check --res 512 --cache "$CACHE" --models "$MODELS" --device cuda:0 2>&1 | tee "$CACHE/logs/check.log"; exit
fi
pids=()
for i in $(seq 0 $((NGPU - 1))); do lane "$i" & pids+=($!); done
# a stop reaches each lane's ingest process, which saves its checkpoint and exits; its lane then ends
trap 'for p in "${pids[@]}"; do pkill -TERM -P "$p" 2>/dev/null; done' TERM INT
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail = 0 ] || { echo "a lane failed: see $CACHE/logs/lanes.log and the source logs; rerun to resume"; exit 1; }
grep -h "done:" "$CACHE"/logs/*_p*.log | tail -n $(( NGPU * $(wc -w <<< "$SOURCES") ))
"$PY" -m tinydit.ingest merge --res 512 --cache "$CACHE" --stats "$STATS" --remove-src 2>&1 | tee "$CACHE/logs/merge.log" || exit 1
"$PY" -m tinydit.ingest check --res 512 --cache "$CACHE" --models "$MODELS" --device cuda:0 2>&1 | tee "$CACHE/logs/check.log"
