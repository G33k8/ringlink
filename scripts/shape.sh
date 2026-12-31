#!/bin/sh
# Shapes this container's outgoing traffic: a token bucket caps the rate,
# netem underneath adds delay. Every node shapes its own egress, so each
# direction of every link is limited. IN_RATE additionally polices
# incoming traffic (drops above the rate, as a congested downlink does;
# shaping it would need an ifb device and a host kernel module).
#
# Usage: shape.sh RATE DELAY [LOSS [IN_RATE]]   e.g. shape.sh 1gbit 100us 0%
set -eu
RATE=${1:?rate, e.g. 1gbit}
DELAY=${2:?delay, e.g. 100us}
LOSS=${3:-0%}
IN_RATE=${4:-}
DEV=${DEV:-eth0}
tc qdisc del dev "$DEV" root 2>/dev/null || true
tc qdisc add dev "$DEV" root handle 1: tbf rate "$RATE" burst "${BURST:-32kb}" latency 50ms
tc qdisc add dev "$DEV" parent 1:1 handle 10: netem delay "$DELAY" loss "$LOSS" limit 100000
if [ -n "$IN_RATE" ]; then
  tc qdisc del dev "$DEV" ingress 2>/dev/null || true
  tc qdisc add dev "$DEV" handle ffff: ingress
  tc filter add dev "$DEV" parent ffff: protocol all u32 match u32 0 0 action police rate "$IN_RATE" burst 256k drop
fi
# Optional: a lower minimum TCP retransmission timeout on the cluster route.
if [ -n "${RTO_MIN:-}" ]; then
  ROUTE=$(ip route show dev "$DEV" | grep -v '^default' | head -1)
  ip route change $ROUTE dev "$DEV" rto_min "$RTO_MIN"
fi
