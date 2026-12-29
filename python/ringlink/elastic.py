"""Elastic all-reduce: keeps going when ranks die and lets new ones in.

    el = Elastic("coord:29400")              # joins; blocks until a group forms
    try:
        el.allreduce(t)                      # like a normal all-reduce...
    except Reconfigured:                     # ...unless the group changed
        ...                                  # discard this step, carry on
    el.sync(state)                           # at a step boundary: admit newcomers

How a failure is handled:
  1. A rank dies; the next collective fails on every survivor within
     milliseconds (abort propagation) or at the deadline (frozen peer).
  2. Each survivor tears down its communicator and asks the coordinator to
     join a new group; the coordinator closes the round after a short wait,
     assigning new ranks to whoever made it.
  3. Survivors build a new ring and re-share `state` (the tensors every rank
     must hold identically) from a rank that was in the old group, then raise
     Reconfigured so the caller can drop the interrupted step.

A restarted process is a newcomer: it joins and waits until the group's
next `sync`, where rank 0 sees it waiting and everyone reconfigures to let
it in; it then receives `state` like any survivor.
"""
import json
import os
import socket
import time

import torch

from . import _C


class Reconfigured(Exception):
    """The group changed during a collective; `state` has been re-shared."""


def _state_hash(state):
    """A 62-bit hash of the exact bytes of `state` (equal states, equal hash)."""
    h = 0
    for t in state:
        words = t.detach().contiguous().view(-1).view(torch.uint8).to(torch.int64)
        weights = torch.arange(1, words.numel() + 1, dtype=torch.int64)
        h = (h * 1_000_003 + int((words * weights).sum())) % (1 << 61)
    return h


def _free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class Elastic:
    def __init__(self, coordinator, member_id=None, timeout_ms=5000, state=None):
        host, port = coordinator.rsplit(":", 1)
        self.coordinator = (host, int(port))
        self.id = member_id or f"{socket.gethostname()}-{os.getpid()}"
        self.timeout_ms = timeout_ms
        self.comm = None
        self.model = None  # cost model measured by the first group; reused on rebuilds
        self.reconfigurations = []  # (epoch, world, seconds it took)
        self.breakdown = []         # (group wait, ring build, state share) seconds per reconfiguration
        self._join(state or [])

    @property
    def rank(self):
        return self.comm.rank

    @property
    def world(self):
        return self.comm.world

    def allreduce(self, tensor, state):
        """Sum `tensor` over the group. On failure: rebuild, re-share `state`, raise Reconfigured."""
        try:
            self.comm.allreduce(tensor)
        except RuntimeError:
            self._join(state)
            raise Reconfigured from None

    def sync(self, state):
        """At a step boundary: let waiting newcomers in. Returns True if the group changed."""
        flag = torch.zeros(1, dtype=torch.int64)
        if self.rank == 0:
            flag[0] = self._ask({"op": "waiting"})["waiting"]
        try:
            self.comm.allreduce(flag, "max")  # everyone learns rank 0's answer
        except RuntimeError:
            self._join(state)
            return True
        if flag.item() == 0:
            return False
        self._join(state)
        return True

    def finish(self, state):
        """Leave only when the whole group is done. Call after the loop.

        Ranks leave together after one empty collective. If it fails, the
        group re-forms (resyncing `state`) and this returns False: the caller
        should keep looping, since `state` may have been rolled back. A
        finishing collective that completes on some ranks only is harmless:
        it changes no state.
        """
        try:
            self.comm.barrier()
            return True
        except RuntimeError:
            self._join(state)
            return False

    def _ask(self, msg):
        with socket.create_connection(self.coordinator) as s, s.makefile("rw") as f:
            f.write(json.dumps(msg) + "\n")
            f.flush()
            return json.loads(f.readline())

    def _join(self, state):
        start = time.monotonic()
        while True:
            self.comm = None  # drop (and close) the old ring before building a new one
            t0 = time.monotonic()
            reply = self._ask({"op": "join", "id": self.id, "port": _free_port(), "model": self.model})
            t1 = time.monotonic()
            try:
                self.comm = _C.Communicator(reply["rank"], reply["world"], reply["master"], reply["port"],
                                            job_id=reply["epoch"], timeout_ms=self.timeout_ms,
                                            connect_timeout_ms=10_000, model=reply["model"])
                t2 = time.monotonic()
                self._share(state, fresh=reply["fresh"])
                self.model = tuple(self.comm.model)
                break
            except RuntimeError:
                continue  # someone failed while the group formed: try again
        self.epoch = reply["epoch"]
        self.reconfigurations.append((self.epoch, self.world, time.monotonic() - start))
        self.breakdown.append((t1 - t0, t2 - t1, time.monotonic() - t2))

    def _share(self, state, fresh):
        """Make `state` identical everywhere, copied from the lowest rank that was here before.

        Survivors usually agree already, but not always: a collective can
        complete on some ranks and fail on others (a ring rank is done once
        it has received every chunk), so one survivor may have applied an
        update the others discarded. A hash of each rank's state, compared
        with min/max, decides whether the broadcast is needed.
        """
        h = _state_hash(state)
        info = torch.tensor([self.world if fresh else self.rank, -int(fresh), h, -h], dtype=torch.int64)
        self.comm.allreduce(info, "min")
        root, anyone_fresh, same = int(info[0]), info[1].item() < 0, info[2].item() == -info[3].item()
        if root == self.world:
            return  # the very first group: nobody has state yet
        if anyone_fresh or not same:
            for t in state:
                self.comm.broadcast(t, root)
