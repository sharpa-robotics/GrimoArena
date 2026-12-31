# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Account for model-active seconds and completed simulated seconds on one execution host."""

import hashlib
import json
import os
import select
import sqlite3
import sys
import tempfile
import time
from pathlib import Path


class BudgetExpired(TimeoutError):
    pass


class ExplorationBudget:
    def __init__(self, root):
        self.root = Path(root)
        path = hashlib.sha256(str(self.root.resolve()).encode()).hexdigest()
        directory = Path(tempfile.gettempdir()) / f"arena-budget-{os.getuid()}"
        directory.mkdir(mode=0o700, exist_ok=True)
        self.db = sqlite3.connect(directory / path, isolation_level=None, timeout=30)

    def initialize(self, seconds):
        self.db.execute("create table if not exists budget(cap real, model real, sim real, last real, closed integer)")
        self.db.execute("create table if not exists calls(id text primary key)")
        self.db.execute("create table if not exists reserved(worker integer primary key, seconds real)")
        self.db.execute("create table if not exists milestones(name text primary key, seconds real)")
        self.db.execute("delete from reserved")
        row = self.db.execute("select cap from budget").fetchone()
        archive = self.root / "budget.json"
        if not row:
            old = json.loads(archive.read_text()) if archive.exists() else {}
            if old.get("first_success_seconds") is not None:
                self.db.execute(
                    "insert or ignore into milestones values(?,?)",
                    ("first_success", old["first_success_seconds"]),
                )
            self.db.execute(
                "insert into budget values(?,?,?,?,?)",
                (
                    seconds,
                    old.get("model_seconds", 0),
                    old.get("simulation_seconds", 0),
                    time.monotonic(),
                    old.get("closed", False),
                ),
            )
        elif row[0] != seconds:
            raise ValueError("Budget limit differs from saved run")
        self.db.execute("delete from calls")
        self.db.execute("update budget set last=?", (time.monotonic(),))
        self.update(archive=True)

    def update(
        self,
        *,
        call=None,
        active=False,
        advance=0.0,
        close=False,
        archive=False,
        reserve=0.0,
        settled=None,
        success=False,
    ):
        self.db.execute("begin immediate")
        try:
            cap, model, sim, last, closed = self.db.execute("select * from budget").fetchone()
            lanes = self.db.execute("select count(*) from calls").fetchone()[0]
            now = time.monotonic()
            held = self.db.execute("select coalesce(sum(seconds),0) from reserved").fetchone()[0]
            if not closed:
                model += min(max(0.0, cap - model - sim - held), max(0.0, now - last) * lanes)
                sim += advance
                closed = close or model + sim >= cap - 1e-8
            if settled is not None:
                row = self.db.execute("select seconds from reserved where worker=?", (os.getpid(),)).fetchone()
                if row is None:
                    raise RuntimeError("Missing reserved simulation step")
                if settled:
                    sim += row[0]
                self.db.execute("delete from reserved where worker=?", (os.getpid(),))
            if reserve and not closed:
                if reserve > cap - model - sim - held + 1e-8:
                    closed = True
                else:
                    self.db.execute("insert into reserved values(?,?)", (os.getpid(), reserve))
            closed = closed or model + sim >= cap - 1e-8
            if call is not None:
                if active and not closed:
                    self.db.execute("insert or ignore into calls values(?)", (call,))
                else:
                    self.db.execute("delete from calls where id=?", (call,))
            self.db.execute(
                "update budget set model=?,sim=?,last=?,closed=?",
                (model, sim, now, closed),
            )
            if success:
                self.db.execute(
                    "insert or ignore into milestones values(?,?)",
                    ("first_success", model + sim),
                )
            if archive or success:
                first = self.db.execute("select seconds from milestones where name='first_success'").fetchone()
                record = dict(
                    first_success_seconds=first[0] if first else None,
                    limit_seconds=cap,
                    model_seconds=model,
                    simulation_seconds=sim,
                    closed=bool(closed),
                    updated_at=time.time(),
                    model_clock="client turn time excluding tool waits",
                )
                path = self.root / "budget.json.tmp"
                path.write_text(json.dumps(record, indent=2))
                path.replace(self.root / "budget.json")
            self.db.commit()
            return bool(closed)
        except BaseException:
            self.db.rollback()
            raise


def relay(root, call):
    """Client reports busy/idle transitions; disconnect stops accrual for this call."""
    meter = ExplorationBudget(root)
    try:
        print("ready", flush=True)
        while True:
            if select.select([sys.stdin.buffer], [], [], 1)[0]:
                line = os.read(0, 4096)
                if not line:
                    break
                for event in line.splitlines():
                    if event not in (b"on", b"off"):
                        raise ValueError("Unknown budget transition")
                    meter.update(call=call, active=event == b"on")
            if meter.update(archive=True):
                return 75
        return 0
    finally:
        meter.update(call=call, archive=True)


if __name__ == "__main__":
    sys.exit(relay(*sys.argv[1:]))
