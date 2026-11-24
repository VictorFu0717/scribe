"""/admin — 唯讀的資料庫檢視頁(開發/維運用)。

為什麼不直接開 sqlite3 看:
  - WAL 模式下用別的程序開檔很容易看到「舊的」快照,還可能卡住寫入
  - vec_chunks 是 sqlite-vec 的虛擬表,沒載入擴充就是 `no such module: vec0`
  - 真正想知道的是「哪幾場沒摘要」「哪些 chunk 沒向量」這種跨表問題,不是單表 dump

**預設不掛載**:要設 config.ADMIN_TOKEN(環境變數 ADMIN_TOKEN)才會出現。
這個頁面看得到所有使用者的逐字稿,所以每個資料端點都要帶 X-Admin-Token。
所有連線一律 `mode=ro` 唯讀開啟 —— 不是靠檢查 SQL 字串擋寫入,是連線本身就寫不了。
"""

from __future__ import annotations

import json
import os
import re

import aiosqlite
import sqlite_vec
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import config

router = APIRouter(tags=["admin"])

_PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "static", "admin.html")


async def require_admin(x_admin_token: str | None = Header(default=None)) -> bool:
    if not config.ADMIN_TOKEN or x_admin_token != config.ADMIN_TOKEN:
        raise HTTPException(401, "需要正確的 X-Admin-Token")
    return True


async def _ro():
    """唯讀連線(含 sqlite-vec)。mode=ro 之後任何寫入都會被 SQLite 自己擋掉。"""
    uri = f"file:{os.path.abspath(config.DB_PATH)}?mode=ro"
    conn = await aiosqlite.connect(uri, uri=True)
    conn.row_factory = aiosqlite.Row
    await conn.enable_load_extension(True)
    await conn.load_extension(sqlite_vec.loadable_path())
    await conn.enable_load_extension(False)
    return conn


async def _rows(conn, sql: str, args=()) -> list[dict]:
    cur = await conn.execute(sql, args)
    return [dict(r) for r in await cur.fetchall()]


async def _one(conn, sql: str, args=()):
    cur = await conn.execute(sql, args)
    r = await cur.fetchone()
    return r[0] if r else None


# ------------------------------------------------------------------ 頁面
@router.get("/admin")
async def admin_page():
    return FileResponse(_PAGE, media_type="text/html")


# ------------------------------------------------------------------ 總覽
@router.get("/admin/api/overview", dependencies=[Depends(require_admin)])
async def overview():
    conn = await _ro()
    try:
        tables = ["users", "meetings", "transcript_segments", "summaries",
                  "translations", "chunks", "meeting_tags", "vec_chunks", "fts_chunks"]
        counts = {}
        for t in tables:
            try:
                counts[t] = await _one(conn, f"SELECT count(*) FROM {t}")
            except Exception as e:
                counts[t] = f"錯誤: {e}"

        # 健康檢查 —— 這些是「看起來正常但其實壞掉」的狀況,單表 dump 看不出來
        health = []
        no_vec = await _one(conn, "SELECT count(*) FROM chunks "
                                  "WHERE id NOT IN (SELECT rowid FROM vec_chunks)")
        if no_vec:
            health.append({"level": "warn", "what": f"{no_vec} 個 chunk 沒有向量",
                           "why": "語意檢索搜不到這些內容",
                           "fix": "POST /meetings/reindex"})
        dup = await _one(conn, "SELECT coalesce(sum(n-1),0) FROM "
                               "(SELECT count(*) n FROM chunks GROUP BY text HAVING n>1)")
        if dup:
            health.append({"level": "warn", "what": f"{dup} 個重複的 chunk 內容",
                           "why": "同一段文字佔掉多個 top-k 名額,排擠其他會議",
                           "fix": "多半是同一個錄音檔上傳多次,刪掉重複的會議"})
        no_sum = await _one(conn, "SELECT count(*) FROM meetings m WHERE NOT EXISTS"
                                  "(SELECT 1 FROM summaries s WHERE s.meeting_id=m.id)")
        if no_sum:
            health.append({"level": "info", "what": f"{no_sum} 場會議沒有摘要",
                           "why": "畫圖與跨會議檢索會退回逐字稿,準確度較差",
                           "fix": "在 App 按「產生摘要」"})
        stuck = await _rows(conn, "SELECT id, title, status FROM meetings "
                                  "WHERE status NOT IN ('done','ready','finished') LIMIT 20")
        if stuck:
            health.append({"level": "info", "what": f"{len(stuck)} 場會議狀態不是 done",
                           "why": "可能是錄到一半斷線",
                           "fix": "、".join(f"{r['title']}({r['status']})" for r in stuck[:5])})

        by_type = await _rows(conn, "SELECT type, count(*) n FROM chunks GROUP BY type")
        by_user = await _rows(conn, "SELECT user_id, count(*) n FROM meetings "
                                    "GROUP BY user_id ORDER BY n DESC")
        files = {}
        for suffix in ("", "-wal", "-shm"):
            path = os.path.abspath(config.DB_PATH) + suffix
            if os.path.exists(path):
                files[os.path.basename(path)] = os.path.getsize(path)
        return {"db": os.path.abspath(config.DB_PATH), "files": files,
                "counts": counts, "health": health,
                "chunks_by_type": by_type, "meetings_by_user": by_user}
    finally:
        await conn.close()


# ------------------------------------------------------------------ 會議
@router.get("/admin/api/meetings", dependencies=[Depends(require_admin)])
async def meetings(user: str = "", q: str = "", tag: str = "",
                   limit: int = Query(100, le=1000), offset: int = 0):
    conn = await _ro()
    try:
        where, args = [], []
        if user:
            where.append("m.user_id = ?"); args.append(user)
        if q:
            where.append("m.title LIKE ?"); args.append(f"%{q}%")
        if tag:
            where.append("EXISTS(SELECT 1 FROM meeting_tags t "
                         "WHERE t.meeting_id=m.id AND t.tag=?)"); args.append(tag)
        sql = f"""
            SELECT m.id, m.user_id, m.title, m.created_at, m.duration_sec, m.status,
                   (SELECT count(*) FROM transcript_segments s WHERE s.meeting_id=m.id) segs,
                   (SELECT count(*) FROM chunks c WHERE c.meeting_id=m.id) chunks,
                   (SELECT count(*) FROM summaries su WHERE su.meeting_id=m.id) has_summary,
                   (SELECT group_concat(tag, ',') FROM meeting_tags t
                      WHERE t.meeting_id=m.id) tags
            FROM meetings m
            {'WHERE ' + ' AND '.join(where) if where else ''}
            ORDER BY m.created_at DESC LIMIT ? OFFSET ?"""
        rows = await _rows(conn, sql, (*args, limit, offset))
        total = await _one(conn, "SELECT count(*) FROM meetings m "
                                 + (f"WHERE {' AND '.join(where)}" if where else ""), tuple(args))
        return {"total": total, "rows": rows}
    finally:
        await conn.close()


@router.get("/admin/api/meetings/{mid}", dependencies=[Depends(require_admin)])
async def meeting_detail(mid: str):
    conn = await _ro()
    try:
        m = await _rows(conn, "SELECT * FROM meetings WHERE id=?", (mid,))
        if not m:
            raise HTTPException(404, "找不到該會議")
        segs = await _rows(conn, "SELECT seq, speaker, start_ms, end_ms, text "
                                 "FROM transcript_segments WHERE meeting_id=? ORDER BY seq", (mid,))
        raw = await _one(conn, "SELECT data FROM summaries WHERE meeting_id=?", (mid,))
        try:
            summary = json.loads(raw) if raw else None
        except Exception:
            summary = raw
        return {
            "meeting": m[0],
            "tags": [r["tag"] for r in await _rows(
                conn, "SELECT tag FROM meeting_tags WHERE meeting_id=?", (mid,))],
            "segments": segs,
            "summary": summary,
            "translations": await _rows(
                conn, "SELECT target, length(text) chars, created_at "
                      "FROM translations WHERE meeting_id=?", (mid,)),
            # has_vec:這塊有沒有進向量庫。沒有 = 語意檢索搜不到它
            "chunks": await _rows(
                conn, "SELECT c.id, c.seq, c.type, length(c.text) chars, c.text, "
                      "EXISTS(SELECT 1 FROM vec_chunks v WHERE v.rowid=c.id) has_vec "
                      "FROM chunks c WHERE c.meeting_id=? ORDER BY c.type, c.seq", (mid,)),
        }
    finally:
        await conn.close()


# ------------------------------------------------------------------ 單表瀏覽
_TABLES = {
    "users": "SELECT id, username, created_at FROM users ORDER BY created_at DESC",
    "meetings": "SELECT * FROM meetings ORDER BY created_at DESC",
    "transcript_segments": "SELECT * FROM transcript_segments ORDER BY meeting_id, seq",
    "summaries": "SELECT meeting_id, length(data) chars, created_at FROM summaries",
    "translations": "SELECT meeting_id, target, length(text) chars, created_at FROM translations",
    "chunks": "SELECT id, user_id, meeting_id, seq, type, text FROM chunks ORDER BY id DESC",
    "meeting_tags": "SELECT tag, meeting_id FROM meeting_tags ORDER BY tag",
    "fts_chunks": "SELECT rowid, text FROM fts_chunks ORDER BY rowid DESC",
}


@router.get("/admin/api/table/{name}", dependencies=[Depends(require_admin)])
async def table(name: str, limit: int = Query(200, le=2000), offset: int = 0):
    if name not in _TABLES:
        raise HTTPException(404, f"不認得的表:{name}(可用:{'、'.join(_TABLES)})")
    conn = await _ro()
    try:
        return {"rows": await _rows(conn, f"{_TABLES[name]} LIMIT ? OFFSET ?", (limit, offset)),
                "total": await _one(conn, f"SELECT count(*) FROM {name}")}
    finally:
        await conn.close()


# ------------------------------------------------------------------ 自由查詢(唯讀)
class SqlReq(BaseModel):
    sql: str
    limit: int = 200


_READONLY = re.compile(r"^\s*(select|with|explain|pragma\s+table_info)\b", re.I)


@router.post("/admin/api/query", dependencies=[Depends(require_admin)])
async def query(req: SqlReq):
    sql = req.sql.strip().rstrip(";")
    if not _READONLY.match(sql):
        raise HTTPException(400, "只接受 SELECT / WITH / EXPLAIN / PRAGMA table_info")
    if ";" in sql:
        raise HTTPException(400, "一次只能跑一句")
    conn = await _ro()      # 真正的保險是這個:連線唯讀,寫不進去
    try:
        cur = await conn.execute(sql)
        rows = [dict(r) for r in await cur.fetchmany(min(req.limit, 2000))]
        return {"rows": rows, "cols": [d[0] for d in cur.description or []]}
    except Exception as e:
        raise HTTPException(400, str(e))
    finally:
        await conn.close()
