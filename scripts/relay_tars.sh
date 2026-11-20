#!/usr/bin/env bash
# Stream gated Hugging Face files to another machine without storing them here and without sending the token
# there: curl here (token from $HF_TOKEN, given to curl on a file descriptor, never on its command line)
# piped into ssh <host> 'cat > <dir>/<file>.part', renamed once both ends succeeded. Files already there are
# skipped, so a rerun fills the gaps.
#
#   scripts/relay_tars.sh <ssh_host> <remote_dir> <first> <last> [parallel]
#   scripts/relay_tars.sh box /data/shards/pexels 1 32 4      # train/00001.tar .. train/00032.tar, 4 at a time
#
# REPO (default animetimm/pexels-tagger-v0-w640-ws-full) and SUBDIR (default train) pick the files.
set -uo pipefail
HOST=${1:?usage: relay_tars.sh <ssh_host> <remote_dir> <first> <last> [parallel]}; DIR=${2:?}; FIRST=${3:?}; LAST=${4:?}
PAR=${5:-4}
export HOST DIR REPO=${REPO:-animetimm/pexels-tagger-v0-w640-ws-full} SUBDIR=${SUBDIR:-train}
[ -n "${HF_TOKEN:-}" ] || { echo "set HF_TOKEN (an account that accepted the dataset's terms)"; exit 1; }
export HF_TOKEN
ssh -n "$HOST" "mkdir -p $DIR" || exit 1

one() {
  local n t0=$SECONDS rc
  n=$(printf %05d "$1").tar
  if ssh -n "$HOST" "test -s $DIR/$n"; then echo "$n: already there"; return 0; fi
  curl -sS -L --fail -K <(printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN") \
    "https://huggingface.co/datasets/$REPO/resolve/main/$SUBDIR/$n" | ssh "$HOST" "cat > $DIR/$n.part"
  rc=("${PIPESTATUS[@]}")
  if [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ] && ssh -n "$HOST" "mv $DIR/$n.part $DIR/$n"; then
    echo "$n: $(ssh -n "$HOST" "stat -c %s $DIR/$n") bytes in $((SECONDS - t0)) s"
  else
    ssh -n "$HOST" "rm -f $DIR/$n.part"; echo "$n: FAILED (curl ${rc[0]}, ssh ${rc[1]}): rerun to retry"; return 1
  fi
}
export -f one
seq "$FIRST" "$LAST" | xargs -P "$PAR" -I{} bash -c 'one {}'
