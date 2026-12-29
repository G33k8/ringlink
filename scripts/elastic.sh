#!/bin/bash
# Runs an elastic job: a coordinator container plus N worker containers on
# shaped links, optionally killing a worker every KILL_EVERY seconds.
#
#   scripts/elastic.sh N RATE DELAY MODE -- COMMAND...
#   MODE: none     no failures
#         kill     every KILL_EVERY s (default 60) kill a random worker and
#                  start it again RESTART_AFTER s (default 15) later; it
#                  rejoins the running group
#         restart  the same kills, but any failure restarts every worker
#                  (they resume from the last checkpoint, like torchrun)
# Rank 0's output is printed; everything goes to results/elastic_*.log.
set -euo pipefail
N=${1:?node count}; RATE=${2:?rate}; DELAY=${3:?delay}; MODE=${4:?none|kill|restart}; shift 4
[ "${1:-}" = "--" ] && shift
CMD="$*"
KILL_EVERY=${KILL_EVERY:-60}; RESTART_AFTER=${RESTART_AFTER:-15}
IMAGE=ringlink; NET=ringlink-net
cd "$(dirname "$0")/.."
docker build -q -t "$IMAGE" -f docker/Dockerfile . >/dev/null
docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
mkdir -p results; rm -f results/diloco_*.txt results/diloco_ckpt.pt

cleanup() { docker rm -f coord $(seq -f "rank%g" 0 $((N - 1))) >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

ENVS=()
while IFS= read -r v; do ENVS+=(-e "$v"); done < <(env | grep -E '^(RINGLINK_|OUTER|H=|OUTER_STEPS|NONIID)' || true)
[ "$MODE" = restart ] && ENVS+=(-e RECOVERY=restart)

docker run -d --name coord --hostname coord --network "$NET" --cpuset-cpus "$(($(nproc) - 1))" "$IMAGE" \
  python3 -m ringlink.coordinator --port 29400 --quorum-wait "${QUORUM_WAIT:-2}" --expect "$N" >/dev/null
for r in $(seq 0 $((N - 1))); do
  docker run -d --name "rank$r" --hostname "rank$r" --network "$NET" --cap-add NET_ADMIN \
    --cpuset-cpus "$((r % ($(nproc) - 1)))" -v "$PWD/results:/ringlink/results" \
    -e COORD=coord:29400 "${ENVS[@]}" "$IMAGE" sh -c "scripts/shape.sh $RATE $DELAY && $CMD" >/dev/null
done

running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
wall_start=$(date +%s)
next_kill=$(( $(date +%s) + KILL_EVERY )); kills=0; restarts=0
# Until rank 0 has finished (it writes its result file last).
while [ ! -f results/diloco_rank0.txt ]; do
  if [ "$MODE" != restart ] && ! running rank0; then break; fi  # rank 0 crashed
  sleep 1
  if [ "$MODE" != none ] && [ "$(date +%s)" -ge "$next_kill" ] && running rank0; then
    victim=rank$(( 1 + RANDOM % (N - 1) ))
    if docker kill "$victim" >/dev/null 2>&1; then
      echo "$(date +%T) killed $victim"; kills=$((kills + 1))
      ( sleep "$RESTART_AFTER"; docker start "$victim" >/dev/null 2>&1; echo "$(date +%T) restarted $victim" ) &
    fi
    next_kill=$(( $(date +%s) + KILL_EVERY ))
  fi
  if [ "$MODE" = restart ]; then
    for r in $(seq 0 $((N - 1))); do
      st=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "rank$r" 2>/dev/null || true)
      if [ "$st" = "exited 1" ]; then
        echo "$(date +%T) failure: restarting every worker from the checkpoint"
        docker restart -t 0 $(seq -f "rank%g" 0 $((N - 1))) >/dev/null; restarts=$((restarts + 1)); break
      fi
    done
  fi
done
wait
for r in $(seq 0 $((N - 1))); do docker logs "rank$r" > "results/elastic_rank$r.log" 2>&1 || true; done
docker logs coord > results/elastic_coord.log 2>&1
grep -h "^done" results/elastic_rank0.log || tail -5 results/elastic_rank0.log
echo "kills=$kills restarts=$restarts wall=$(( $(date +%s) - wall_start ))s"
echo "checksums:"; cat results/diloco_rank*.txt 2>/dev/null | awk '{print $1}' | sort | uniq -c
