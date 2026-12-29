"""Membership coordinator for elastic ringlink jobs.

Workers never talk to each other about who is alive; they ask this process.
Each *round* produces a new group (an epoch): the members that joined, given
ranks 0..n-1 in the order of their ids, rank 0's address and port for the
ring's own rendezvous, and a job id so old and new rings never connect.

A round closes when either
  - every member of the current group has joined, plus any newcomers that
    are waiting (nobody is missing: a planned reconfiguration), or
  - QUORUM_WAIT seconds after the first current member joined (someone died:
    carry on with whoever made it, if at least MIN_WORLD did).
Only the current group can form the next one: newcomers, and stragglers
from older groups, wait until the current group's next sync point. At
start-up (no group yet) the round closes when --expect workers have joined,
or after a longer start-up wait.

Protocol: one JSON object per line over TCP.
  -> {"op": "join", "id": str, "port": int, "model": [a, b, g] | null}
                                                  held until the round closes
  <- {"epoch": int, "rank": int, "world": int, "master": str, "port": int,
      "fresh": bool, "model": [a, b, g] | null}   fresh: not in the last group
     model: the network cost model every member must use (from a member that
     has measured one); null means nobody has, so everyone calibrates.
  -> {"op": "waiting"}                            <- {"waiting": int}
     how many newcomers are waiting to be let in (polled at sync points)

Run: python -m ringlink.coordinator --port 29400 [--quorum-wait 2] [--min-world 2] [--expect N]
"""
import argparse
import json
import socket
import threading
import time


class Coordinator:
    def __init__(self, quorum_wait, min_world, expect, startup_wait=30.0):
        self.quorum_wait = quorum_wait
        self.min_world = min_world
        self.expect = expect          # first round: close as soon as this many joined
        self.startup_wait = startup_wait
        self.lock = threading.Condition()
        self.epoch = 0
        self.members = []             # ids in the current group
        self.joining = {}             # id -> (host, port) for the open round
        self.timer_started = None     # when this round's quorum timer started
        self.result = None            # replies of the last closed round

    def waiting(self):
        with self.lock:
            return len([i for i in self.joining if i not in self.members])

    def join(self, member, host, port, model=None):
        with self.lock:
            self.joining[member] = (host, port, model)
            # The quorum timer runs only once the *current group* is
            # re-forming: from the first join at start-up, or from the first
            # current member's join later. Newcomers and stragglers from older
            # groups never start it, so they can never form a group of their
            # own (that would be a second, independent group: split brain).
            if self.timer_started is None and (not self.members or member in self.members):
                self.timer_started = time.monotonic()
                wait = self.startup_wait if not self.members else self.quorum_wait
                threading.Thread(target=self._close_after, args=(wait, self.timer_started), daemon=True).start()
            epoch = self.epoch
            if self._everyone_here():
                self._close()
            while self.epoch == epoch:
                self.lock.wait()
            return self.result.get(member)

    def _everyone_here(self):
        if not self.members:  # first round
            return self.expect > 0 and len(self.joining) >= self.expect
        return all(m in self.joining for m in self.members)

    def _close_after(self, wait, started):
        time.sleep(wait)
        with self.lock:
            if self.timer_started != started:
                return  # that round already closed
            if len(self.joining) >= self.min_world:
                self._close()  # someone is missing: carry on without them
            else:  # too few to continue: keep waiting
                self.timer_started = time.monotonic()
                threading.Thread(target=self._close_after, args=(wait, self.timer_started), daemon=True).start()

    def _close(self):
        ids = sorted(self.joining)
        master_host, master_port, _ = self.joining[ids[0]]
        # Every member must choose algorithms from the same model, and
        # calibrating is itself collective, so the group gets one model here,
        # before any collective runs: a current member's if any has one.
        models = [self.joining[m][2] for m in sorted(ids, key=lambda m: m not in self.members)]
        model = next((m for m in models if m), None)
        self.epoch += 1
        self.result = {member: {"epoch": self.epoch, "rank": rank, "world": len(ids), "master": master_host,
                                "port": master_port, "fresh": member not in self.members, "model": model}
                       for rank, member in enumerate(ids)}
        print(f"epoch {self.epoch}: {len(ids)} members, dropped "
              f"{sorted(set(self.members) - set(ids))}, added {sorted(set(ids) - set(self.members))}", flush=True)
        self.members, self.joining, self.timer_started = ids, {}, None
        self.lock.notify_all()


def serve(port, quorum_wait, min_world, expect):
    coord = Coordinator(quorum_wait, min_world, expect)
    server = socket.create_server(("", port), reuse_port=True)
    print(f"coordinator on :{port}", flush=True)

    def handle(conn, addr):
        with conn, conn.makefile("rw") as f:
            for line in f:
                msg = json.loads(line)
                if msg["op"] == "join":
                    reply = coord.join(msg["id"], addr[0], msg["port"], msg.get("model"))
                elif msg["op"] == "waiting":
                    reply = {"waiting": coord.waiting()}
                else:
                    reply = {"error": "unknown op"}
                f.write(json.dumps(reply) + "\n")
                f.flush()

    while True:
        conn, addr = server.accept()
        threading.Thread(target=handle, args=(conn, addr), daemon=True).start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=29400)
    ap.add_argument("--quorum-wait", type=float, default=2.0)
    ap.add_argument("--min-world", type=int, default=2)
    ap.add_argument("--expect", type=int, default=0, help="initial world size (0: wait --quorum-wait)")
    a = ap.parse_args()
    serve(a.port, a.quorum_wait, a.min_world, a.expect)
