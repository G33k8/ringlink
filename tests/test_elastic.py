#!/usr/bin/env python3
"""Elastic membership: a rank dies, the rest carry on, a new one joins.

Run: python tests/test_elastic.py   (exits non-zero on failure)
"""
import os
import random
import socket
import sys
import threading
import time

import torch
import torch.multiprocessing as mp

from ringlink import coordinator
from ringlink.elastic import Elastic, Reconfigured

STEPS = 60


def free_port():
    # Below the kernel's ephemeral range, so no listener or outgoing
    # connection can take it between this check and the test's bind.
    while True:
        port = random.randint(20000, 32000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass


def worker(rank_hint, coord, die_at, results):
    torch.manual_seed(0)
    os.environ["RINGLINK_HOST"] = "127.0.0.1"
    # Shared state every rank must hold identically: "weights" and a step counter.
    weights = torch.zeros(1000)
    step = torch.zeros(1, dtype=torch.int64)
    state = [weights, step]
    el = Elastic(coord, member_id=f"w{rank_hint}", timeout_ms=1000, state=state)
    worlds = []
    while step.item() < STEPS:
        if die_at is not None and step.item() == die_at:
            os._exit(0)  # crash: no goodbye, sockets closed by the kernel
        update = torch.ones(1000)
        try:
            el.allreduce(update, state)
        except Reconfigured:
            continue  # this step's update is lost; state came from a survivor
        weights += update / el.world  # every rank adds the same average
        step += 1
        worlds.append(el.world)
        el.sync(state)
        time.sleep(0.1)
    results[rank_hint] = (weights.clone(), worlds, el.reconfigurations)


def late_joiner(coord, results, delay):
    time.sleep(delay)
    worker(9, coord, None, results)


def main():
    port = free_port()
    threading.Thread(target=coordinator.serve, args=(port, 1.0, 2, 3), daemon=True).start()
    coord = f"127.0.0.1:{port}"
    with mp.Manager() as m:
        results = m.dict()
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=worker, args=(r, coord, 8 if r == 2 else None, results)) for r in range(3)]
        procs.append(ctx.Process(target=late_joiner, args=(coord, results, 3.0)))
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
        assert set(results.keys()) == {0, 1, 9}, f"finished: {sorted(results.keys())}"
        w0 = results[0][0]
        for r in (1, 9):
            assert torch.equal(w0, results[r][0]), f"worker {r} weights differ"
        # Every completed step added exactly 1.0 per element, whatever the world size.
        assert torch.allclose(w0, torch.full((1000,), float(STEPS))), w0[:3]
        worlds = results[0][1]
        assert 3 in worlds and 2 in worlds, worlds
        print(f"elastic: ok (world sizes seen by worker 0: {sorted(set(worlds))}; "
              f"reconfigurations: {[(e, w, round(t, 2)) for e, w, t in results[0][2]]})")




def diverging_worker(rank_hint, coord, results):
    os.environ["RINGLINK_HOST"] = "127.0.0.1"
    weights = torch.zeros(100)
    step = torch.zeros(1, dtype=torch.int64)
    state = [weights, step]
    el = Elastic(coord, member_id=f"w{rank_hint}", timeout_ms=1000, state=state)
    while step.item() < 20:
        if step.item() == 5 and rank_hint == 1 and not results.get("diverged"):
            # What a collective that completed on this rank but failed on
            # the others leaves behind: this rank applied an update they
            # discarded.
            weights += 1.0
            results["diverged"] = True
        if step.item() == 6 and rank_hint == 2:
            os._exit(0)  # forces a reconfiguration
        update = torch.ones(100)
        try:
            el.allreduce(update, state)
        except Reconfigured:
            continue
        weights += update / el.world
        step += 1
        el.sync(state)
    el.finish(state)
    results[rank_hint] = weights.clone()


def test_survivors_that_diverged_are_resynced():
    port = free_port()
    threading.Thread(target=coordinator.serve, args=(port, 1.0, 2, 3), daemon=True).start()
    with mp.Manager() as m:
        results = m.dict()
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=diverging_worker, args=(r, f"127.0.0.1:{port}", results)) for r in range(3)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(60)
        assert torch.equal(results[0], results[1]), (results[0][:3], results[1][:3])


def test_coordinator_has_no_split_brain():
    """Stragglers from an old group must not form a group of their own.

    Found on the cluster: a newcomer's join started the round timer; when
    the current members began rejoining at a sync point, the old timer
    closed the round after only some had arrived, and the rest then formed
    a second, independent group.
    """
    c = coordinator.Coordinator(quorum_wait=0.5, min_world=2, expect=4)
    out = {}

    def join(m):
        out[m] = c.join(m, "127.0.0.1", 1)

    def joins(ms, wait=3):
        ts = [threading.Thread(target=join, args=(m,), daemon=True) for m in ms]
        for t in ts:
            t.start()
        return ts

    for t in joins(["a", "b", "c", "d"]):
        t.join(3)
    assert c.members == ["a", "b", "c", "d"]
    newcomer = joins(["x"])
    time.sleep(1.0)  # longer than quorum_wait: the newcomer's timer has long expired
    first = joins(["a", "b"])
    time.sleep(0.1)
    rest = joins(["c", "d"])
    for t in first + rest + newcomer:
        t.join(3)
    assert c.members == ["a", "b", "c", "d", "x"], c.members
    # A member of an old group that turns up late is a newcomer: it waits
    # for the current group instead of starting its own.
    late = joins(["e"])
    time.sleep(1.0)
    assert c.members == ["a", "b", "c", "d", "x"] and c.epoch == 2, (c.members, c.epoch)
    assert late[0].is_alive()


if __name__ == "__main__":
    test_coordinator_has_no_split_brain()
    print("coordinator split-brain: ok")
    test_survivors_that_diverged_are_resynced()
    print("diverged survivors resynced: ok")
    main()
    sys.exit(0)
