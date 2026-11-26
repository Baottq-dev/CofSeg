"""Tài khoản và phiên (Chương V, Security): mật khẩu băm có muối (scrypt), phiên là token ngẫu nhiên
lưu SQLite, gửi bằng cookie HttpOnly. Hai vai trò: viewer và admin."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request

from . import config as C
from . import db

SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


def hash_pw(pw: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode("utf-8"), salt=salt, **SCRYPT)
    return h.hex(), salt.hex()


def check_pw(pw: str, h: str, salt: str) -> bool:
    got, _ = hash_pw(pw, bytes.fromhex(salt))
    return hmac.compare_digest(got, h)


def add_user(username: str, pw: str, role: str) -> None:
    if role not in ("viewer", "admin"):
        raise ValueError("role phải là viewer hoặc admin")
    if len(pw) < 8:
        raise ValueError("mật khẩu cần ít nhất 8 ký tự")
    h, s = hash_pw(pw)
    db.x("insert into users (username, pw_hash, salt, role, created) values (?,?,?,?,?)",
         (username, h, s, role, time.time()))


USERNAME_RE = re.compile(r"[A-Za-z0-9._-]{3,32}")
REGISTER_LIMIT = (10, 3600.0)        # mỗi địa chỉ máy tối đa 10 lần thử đăng ký trong 1 giờ
_reg_seen: dict[str, deque] = defaultdict(deque)
_reg_lock = threading.Lock()


class RegisterError(ValueError):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def register(username: str, pw: str, client: str = "") -> str:
    """Người dùng tự tạo tài khoản. Luôn là vai trò viewer (chỉ thấy lần bay của mình); quản trị vẫn chỉ tạo bằng
    `python -m webapp.manage add-user`. Trả token phiên để đăng nhập luôn."""
    now = time.time()
    with _reg_lock:
        q = _reg_seen[client]
        while q and q[0] < now - REGISTER_LIMIT[1]:
            q.popleft()
        if len(q) >= REGISTER_LIMIT[0]:
            raise RegisterError("too many sign-up attempts from this computer, try again later", 429)
        q.append(now)
    username = username.strip()
    if not USERNAME_RE.fullmatch(username):
        raise RegisterError("user name: 3 to 32 characters, letters, digits, dot, dash or underscore")
    if not 8 <= len(pw) <= 128:
        raise RegisterError("password: 8 to 128 characters")
    if pw.lower() == username.lower():
        raise RegisterError("the password must differ from the user name")
    if db.q("select 1 from users where lower(username)=lower(?)", (username,), one=True):
        raise RegisterError("this user name is taken", 409)
    add_user(username, pw, "viewer")
    tok = login(username, pw)
    assert tok
    return tok


def login(username: str, pw: str) -> str | None:
    u = db.q("select * from users where username=?", (username,), one=True)
    if not u or not check_pw(pw, u["pw_hash"], u["salt"]):
        return None
    tok = secrets.token_urlsafe(32)
    now = time.time()
    db.x("insert into sessions (token, user_id, created, expires) values (?,?,?,?)",
         (tok, u["id"], now, now + C.SESSION_HOURS * 3600))
    return tok


def logout(tok: str) -> None:
    db.x("delete from sessions where token=?", (tok,))


def current_user(request: Request) -> dict:
    tok = request.cookies.get(C.COOKIE)
    if not tok:
        raise HTTPException(401, "not signed in")
    r = db.q("select u.id, u.username, u.role, s.expires from sessions s join users u on u.id=s.user_id "
             "where s.token=?", (tok,), one=True)
    if not r or r["expires"] < time.time():
        raise HTTPException(401, "session expired")
    return dict(id=r["id"], username=r["username"], role=r["role"])


def require_admin(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(403, "administrators only")
    return user


def can_access_flight(user: dict, flight: dict) -> bool:
    return user["role"] == "admin" or flight["owner_id"] == user["id"]
