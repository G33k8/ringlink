#!/bin/bash
# Injects one fault into rank $VICTIM of a running all-reduce loop and
# reports how long the surviving ranks took to notice.
#
#   scripts/fault.sh MODE [N] [TIMEOUT_MS]
#   MODE: kill      process dies; the kernel closes its sockets
#         pause     process frozen (SIGSTOP); its sockets stay open
#         partition all its packets dropped (netem loss 100%)
set -euo pipefail
MODE=${1:?kill|pause|partition}; N=${2:-8}; TIMEOUT=${3:-2000}; VICTIM=${VICTIM:-3}
cd "$(dirname "$0")/.."
mkdir -p results && rm -f results/fault_rank*.txt
RINGLINK_TIMEOUT_MS=$TIMEOUT RINGLINK_ALGO=ring scripts/cluster.sh "$N" 1gbit 100us -- build/ringlink_fault_probe \
  > /tmp/ringlink-fault.log 2>&1 &
CLUSTER=$!
# Wait for every container, then let rendezvous, calibration and a few
# hundred all-reduces run.
for _ in $(seq 600); do
  [ "$(docker ps --filter name=rank --format '{{.Names}}' | wc -l)" -ge "$N" ] && break
  sleep 0.2
done
sleep 5
# Stamped before the docker CLI call, so reported times include docker's own
# latency (tens of ms): they are upper bounds on detection time.
INJECT=$(date +%s%6N)
case $MODE in
  kill) docker kill "rank$VICTIM" >/dev/null ;;
  pause) docker pause "rank$VICTIM" >/dev/null ;;
  partition) docker exec "rank$VICTIM" tc qdisc change dev eth0 parent 1:1 handle 10: netem loss 100% ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
# Wait until every survivor has reported (or 30 s).
for _ in $(seq 300); do
  [ "$(ls results/fault_rank*.txt 2>/dev/null | grep -vc "/fault_rank$VICTIM.txt")" -ge $((N - 1)) ] && break
  sleep 0.1
done
docker rm -f "rank$VICTIM" >/dev/null 2>&1 || true
wait $CLUSTER || true
python3 - "$INJECT" "$VICTIM" "$MODE" <<'PY'
import glob, sys
inject, victim, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]
times = []
for p in sorted(glob.glob("results/fault_rank*.txt")):
    if p.endswith(f"/fault_rank{victim}.txt"):
        continue
    t, msg = open(p).read().split(" ", 1)
    times.append((int(t) - inject) / 1000)
    print(f"  {p.split('_')[-1][:-4]}: {times[-1]:8.1f} ms  {msg.strip()[:90]}")
if times:
    print(f"{mode}: first rank noticed after {min(times):.1f} ms, all {len(times)} survivors after {max(times):.1f} ms")
PY
