#!/usr/bin/env python3
"""scribe server — 入口。

語音會議助理的 server 端。組裝 FastAPI app、啟動時載入模型 + 初始化 DB、掛載路由。
細節見各模組與 README.md:
    app/config.py            設定
    app/models.py            本地 ASR/語者 模型
    app/db.py                SQLite 儲存(meetings/transcripts/summaries)
    app/ws.py                /ws/asr 即時轉錄 + 說話者辨識 + 定稿寫入
    app/routers/meetings.py  會議 CRUD
    app/routers/admin.py     /admin 唯讀 DB 檢視(設了 ADMIN_TOKEN 才掛載)
    app/chat_qa.py           /meeting/chat 單場問答(舊端點,待 agentic 助理取代)

執行:
    python main.py           # 預設 :8005(需先起 Qwen3-ASR@:9000、對話 LLM@:8004)

    # 完整指令
    ADMIN_TOKEN=<自己產一組,別用在 repo 裡看得到的值> CHAT_BASE_URL=http://localhost:11434/v1 CHAT_MODEL=qwen3.8:latest CHAT_API_KEY=ollama AUTH_REQUIRED=1 DIARIZE_SEGMENT=speaker STREAM_BACKEND=nano .venv/bin/python main.py
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config, db, models, nano_asr
from app.assistant import router as assistant_router
from app.auth import router as auth_router
from app.chat_qa import router as qa_router
from app.routers.meetings import router as meetings_router
from app.summarize import router as summary_router
from app.translate import router as translate_router
from app.upload import router as upload_router
from app.ws import router as ws_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db()
    await models.startup()
    await nano_asr.warmup()      # STREAM_BACKEND=nano 才會真的載入(否則零顯存)
    yield
    await models.shutdown()
    nano_asr.shutdown()


app = FastAPI(title="scribe server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(ws_router)
app.include_router(meetings_router)
app.include_router(summary_router)
app.include_router(translate_router)
app.include_router(upload_router)
app.include_router(assistant_router)
app.include_router(qa_router)

# /admin 唯讀資料庫檢視 —— 看得到所有使用者的逐字稿,所以設了 ADMIN_TOKEN 才掛載
if config.ADMIN_TOKEN:
    from app.routers.admin import router as admin_router
    app.include_router(admin_router)
    print("[admin] /admin 已啟用(需帶 X-Admin-Token)")


@app.get("/health")
async def health():
    # 預覽後端回報的是**實際生效的**,不是 STREAM_BACKEND 設定值:nano 載入失敗
    # 會安靜退回 paraformer,只看設定值會以為還在跑 nano(見 nano_asr.status())。
    nano = nano_asr.status()
    return {
        "status": "ok",
        "loaded": models.is_loaded(),
        "preview_backend": "nano" if nano == "ready" else "paraformer",
        "nano_status": nano,                      # off | loading | ready | failed
        "preview_model": config.NANO_MODEL if nano == "ready" else config.STREAM_MODEL,
        "vad_model": config.VAD_MODEL,
        "finalize_model": config.QWEN_MODEL,
        "vllm": config.VLLM_BASE_URL,
        "chat_llm": config.CHAT_BASE_URL,
    }


if __name__ == "__main__":
    import uvicorn

    # 單一 worker:模型只載一份;併發靠 async 連線 + vLLM continuous batching(見 README「併發模型」)
    uvicorn.run(app, host="0.0.0.0", port=config.PORT, workers=1)
