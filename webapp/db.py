"""SQLite: tài khoản, phiên, lần bay, số đo thời gian. Mỗi lần bay là một bản ghi + một thư mục kết quả."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager

from . import config as C

_lock = threading.Lock()

SCHEMA = """
create table if not exists users (
  id integer primary key, username text unique not null, pw_hash text not null, salt text not null,
  role text not null check (role in ('viewer','admin')), created real not null);
create table if not exists sessions (
  token text primary key, user_id integer not null references users(id) on delete cascade,
  created real not null, expires real not null);
create table if not exists flights (
  id text primary key, owner_id integer not null references users(id),
  field text not null, flight_date text, n_images integer default 0, source text not null,
  status text not null, model text, estimator text, created real not null, finished real,
  error text, progress text, summary text, name text);
create table if not exists timings (
  id integer primary key, ts real not null, flight_id text, kind text not null, data text not null);
"""


@contextmanager
def conn():
    with _lock:
        c = sqlite3.connect(C.DB_PATH, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("pragma foreign_keys = on")
        try:
            yield c
            c.commit()
        finally:
            c.close()


def init() -> None:
    C.ensure_dirs()
    with conn() as c:
        c.executescript(SCHEMA)
        cols = {r[1] for r in c.execute("pragma table_info(flights)")}
        if "name" not in cols:   # cơ sở dữ liệu tạo trước 22/11: thêm cột tên lần bay
            c.execute("alter table flights add column name text")


def q(sql: str, args=(), one=False):
    with conn() as c:
        cur = c.execute(sql, args)
        rows = [dict(r) for r in cur.fetchall()]
    return (rows[0] if rows else None) if one else rows


def x(sql: str, args=()):
    with conn() as c:
        c.execute(sql, args)


def add_timing(kind: str, data: dict, flight_id: str | None = None) -> None:
    x("insert into timings (ts, flight_id, kind, data) values (?,?,?,?)", (time.time(), flight_id, kind, json.dumps(data)))


def recent_timings(kind: str, n: int = 200) -> list[dict]:
    rows = q("select data from timings where kind=? order by id desc limit ?", (kind, n))
    return [json.loads(r["data"]) for r in rows]
