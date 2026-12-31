#!/bin/bash
# Runs a command on N containers that act as N machines.
#
#   scripts/cluster.sh N RATE DELAY -- COMMAND...
#   scripts/cluster.sh 2 1gbit 100us -- build/ringlink_pingpong
#
# Each container gets its own CPU core(s) (--cpuset-cpus, CORES_PER_RANK,
# default 1) so ranks do not steal each other's cycles, and shapes its own link before starting.
# Rank 0's output is printed; the others go to /tmp/ringlink-rank<r>.log.
# RINGLINK_* variables are passed through; ./results is mounted for CSVs
# and traces.
set -euo pipefail
N=${1:?node count}; RATE=${2:?rate}; DELAY=${3:?delay}; shift 3
[ "${1:-}" = "--" ] && shift
CORES=$(nproc)
CPR=${CORES_PER_RANK:-1}  # cores pinned to each container
if [ $((N * CPR)) -gt "$CORES" ]; then
  echo "warning: $N ranks on $CORES cores, CPU contention will distort results" >&2
fi

IMAGE=ringlink
NET=ringlink-net
cd "$(dirname "$0")/.."
docker build -q -t "$IMAGE" -f docker/Dockerfile . >/dev/null
docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null

cleanup() { for r in $(seq 0 $((N - 1))); do docker rm -f "rank$r" >/dev/null 2>&1 || true; done; }
trap cleanup EXIT
cleanup

# Forward RINGLINK_* settings (algorithm, segment size, trace path...).
ENVS=()
while IFS= read -r v; do ENVS+=(-e "$v"); done < <(env | grep '^RINGLINK_' || true)
mkdir -p results

# Degraded ranks: SLOW_RANK=k (or a list, 2,5) with any of SLOW_RATE (its
# link rate), SLOW_DIR (out, the default: its sends; in: its receives,
# policed; both), SLOW_LOSS (packet loss on its sends), SLOW_CPUS (CPU
# quota, e.g. 0.25).
# RTO_MIN (e.g. 5ms) lowers TCP's minimum retransmission timeout on every
# rank (Linux default 200 ms). DOCKER_ARGS adds raw docker run options,
# e.g. "--sysctl net.ipv4.tcp_slow_start_after_idle=0".
for r in $(seq $((N - 1)) -1 0); do
  R_RATE=$RATE; R_LOSS=0%; R_CPU=(); R_IN=
  if [[ ",${SLOW_RANK:-}," == *",$r,"* ]]; then
    case ${SLOW_DIR:-out} in
      out) R_RATE=${SLOW_RATE:-$RATE} ;;
      in) R_IN=${SLOW_RATE:-$RATE} ;;
      both) R_RATE=${SLOW_RATE:-$RATE}; R_IN=${SLOW_RATE:-$RATE} ;;
      *) echo "SLOW_DIR must be out, in or both" >&2; exit 2 ;;
    esac
    R_LOSS=${SLOW_LOSS:-0%}
    [ -n "${SLOW_CPUS:-}" ] && R_CPU=(--cpus "$SLOW_CPUS")
  fi
  docker run -d --name "rank$r" --hostname "rank$r" --network "$NET" \
    --cap-add NET_ADMIN --cpuset-cpus "$(( (r * CPR) % CORES ))-$(( (r * CPR) % CORES + CPR - 1 ))" -v "$PWD/results:/ringlink/results" \
    -e RANK="$r" -e WORLD_SIZE="$N" -e MASTER_ADDR=rank0 -e MASTER_PORT=29500 "${ENVS[@]}" \
    "${R_CPU[@]}" -e RTO_MIN="${RTO_MIN:-}" ${DOCKER_ARGS:-} \
    "$IMAGE" sh -c "scripts/shape.sh $R_RATE $DELAY $R_LOSS $R_IN && $*" >/dev/null
done

for r in $(seq 1 $((N - 1))); do
  docker wait "rank$r" >/dev/null
  docker logs "rank$r" > "/tmp/ringlink-rank$r.log" 2>&1
done
status=$(docker wait rank0)
docker logs rank0
exit "$status"
