#!/bin/sh
# Shapes this container's outgoing traffic: a token bucket caps the rate,
# netem underneath adds delay. Every node shapes its own egress, so each
# direction of every link is limited. netem only touches egress, so a
# single degraded node (cluster.sh SLOW_*) is slowed on its sends only;
# shaping its incoming traffic would need an ifb device (not done).
#
# Usage: shape.sh RATE DELAY [LOSS]   e.g. shape.sh 1gbit 100us 0%
set -eu
RATE=${1:?rate, e.g. 1gbit}
DELAY=${2:?delay, e.g. 100us}
LOSS=${3:-0%}
DEV=${DEV:-eth0}
tc qdisc del dev "$DEV" root 2>/dev/null || true
tc qdisc add dev "$DEV" root handle 1: tbf rate "$RATE" burst 32kb latency 50ms
tc qdisc add dev "$DEV" parent 1:1 handle 10: netem delay "$DELAY" loss "$LOSS" limit 100000
# Optional: a lower minimum TCP retransmission timeout on the cluster route.
if [ -n "${RTO_MIN:-}" ]; then
  ROUTE=$(ip route show dev "$DEV" | grep -v '^default' | head -1)
  ip route change $ROUTE dev "$DEV" rto_min "$RTO_MIN"
fi
