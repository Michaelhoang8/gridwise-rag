"""The operations database the agent can query: live outages, transformer assets, crews, work orders (SQLite)."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path

DB = Path(os.environ.get("GRIDWISE_DB", ".cache/ops.sqlite3"))

SEED_OUTAGES = [
    # id, feeder, area, customers, cause, status, crew, minutes ago, etr hours, critical
    ("OUT-2291", "F-305", "Bragg Creek", 1180, "Tree contact during wind storm", "crew on site", "Crew 7 (Okafor)", 95, 3.0, ""),
    ("OUT-2292", "F-214", "Airdrie east", 640, "Underground cable fault", "assessing", "Crew 3 (Lindqvist)", 40, None, "Airdrie Urgent Care"),
    ("OUT-2293", "F-411", "High River", 85, "Blown cutout fuse", "restoring", "Crew 11 (Reyes)", 25, 1.0, ""),
    ("OUT-2294", "F-101", "Cochrane north", 3850, "Substation breaker trip", "dispatched", "Crew 2 (Nakamura)", 12, None, "Cochrane Water Treatment Plant"),
]
SEED_ASSETS = [
    # id, model, kva, feeder, location, installed, last_inspected, condition, loading_pct
    ("TX-40712", "CP-PMT-50", 50, "F-214", "88 Kingsview Blvd, Airdrie", 1991, "2026-02-14", "oil leak at gasket", 96),
    ("TX-40733", "CP-PMT-75", 75, "F-214", "12 Bayside Pt, Airdrie", 2015, "2024-06-02", "good", 128),
    ("TX-51020", "CP-PMT-25", 25, "F-305", "Range Rd 51, Bragg Creek", 1982, "2025-09-30", "tank corrosion 3/5", 74),
    ("TX-51044", "CP-PMT-100", 100, "F-305", "Bragg Creek Trading Post", 2009, "2023-11-18", "good", 81),
    ("TX-60391", "CP-PMT-50", 50, "F-411", "4 Avenue SW, High River", 1999, "2026-07-21", "good", 63),
]


class OpsDB:
    def __init__(self, path: Path = DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS outages (id TEXT PRIMARY KEY, feeder TEXT, area TEXT, customers INT, cause TEXT, status TEXT,
              crew TEXT, started REAL, etr REAL, critical TEXT);
            CREATE TABLE IF NOT EXISTS assets (id TEXT PRIMARY KEY, model TEXT, kva INT, feeder TEXT, location TEXT, installed INT,
              last_inspected TEXT, condition TEXT, loading_pct INT);
            CREATE TABLE IF NOT EXISTS work_orders (id TEXT PRIMARY KEY, asset TEXT, priority TEXT, description TEXT, status TEXT,
              requested_by TEXT, created REAL, approved_by TEXT);""")
        if not self.db.execute("SELECT COUNT(*) FROM outages").fetchone()[0]:
            self.reset()

    def reset(self) -> None:
        now = time.time()
        with self.lock, self.db:
            for t in ("outages", "assets", "work_orders"):
                self.db.execute(f"DELETE FROM {t}")
            for o in SEED_OUTAGES:
                self.db.execute("INSERT INTO outages VALUES (?,?,?,?,?,?,?,?,?,?)",
                                (*o[:7], now - o[7] * 60, (now + o[8] * 3600) if o[8] else None, o[9]))
            self.db.executemany("INSERT INTO assets VALUES (?,?,?,?,?,?,?,?,?)", SEED_ASSETS)

    def q(self, sql: str, *args) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    # ------------------------------------------------------------------ tools
    def list_outages(self, area: str | None = None) -> list[dict]:
        rows = self.q("SELECT * FROM outages ORDER BY customers DESC")
        if area:
            rows = [r for r in rows if area.lower() in (r["area"] + " " + r["feeder"] + " " + r["id"]).lower()]
        return [self._outage(r) for r in rows]

    def get_outage(self, outage_id: str) -> dict:
        rows = self.q("SELECT * FROM outages WHERE id = ?", outage_id.strip().upper())
        if not rows:
            return {"error": f"no outage {outage_id}"}
        return self._outage(rows[0])

    @staticmethod
    def _outage(r: dict) -> dict:
        now = time.time()
        return {"id": r["id"], "feeder": r["feeder"], "area": r["area"], "customers_out": r["customers"], "cause": r["cause"],
                "status": r["status"], "crew": r["crew"], "minutes_since_start": int((now - r["started"]) / 60),
                "etr_hours_from_now": round((r["etr"] - now) / 3600, 1) if r["etr"] else None,
                "critical_facility": r["critical"] or None}

    def get_asset(self, asset_id: str) -> dict:
        rows = self.q("SELECT * FROM assets WHERE id = ?", asset_id.strip().upper())
        if not rows:
            return {"error": f"no asset {asset_id}"}
        a = rows[0]
        a["age_years"] = 2026 - a["installed"]
        return a

    def assets_on_feeder(self, feeder: str) -> list[dict]:
        return self.q("SELECT id, model, kva, location, installed, condition, loading_pct FROM assets WHERE feeder = ?", feeder.strip().upper())

    def create_work_order(self, asset_id: str, priority: str, description: str, requested_by: str = "gridwise-agent") -> dict:
        if not self.q("SELECT id FROM assets WHERE id = ?", asset_id.strip().upper()):
            return {"error": f"no asset {asset_id}"}
        n = self.q("SELECT COUNT(*) AS n FROM work_orders")[0]["n"]
        wo = f"WO-{88410 + n}"
        with self.lock, self.db:
            self.db.execute("INSERT INTO work_orders VALUES (?,?,?,?,?,?,?,?)",
                            (wo, asset_id.upper(), priority, description, "pending approval", requested_by, time.time(), None))
        return {"work_order": wo, "status": "pending approval", "note": "A supervisor must approve this in Gridwise before it is dispatched."}

    def approve(self, wo: str, who: str) -> dict:
        with self.lock, self.db:
            cur = self.db.execute("UPDATE work_orders SET status='approved', approved_by=? WHERE id=? AND status='pending approval'", (who, wo))
        return {"work_order": wo, "approved": cur.rowcount == 1}

    def work_orders(self) -> list[dict]:
        return self.q("SELECT * FROM work_orders ORDER BY created DESC")
