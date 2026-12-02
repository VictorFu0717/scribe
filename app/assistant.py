"""⑤ agentic 個人助理 — POST /assistant/chat (SSE 串流)。

手寫 agent loop:LLM 拿到工具清單,自己決定要不要呼叫(多輪),最後串流答案。
工具註冊表好擴充(加工具 = 加一個 schema + handler)。目前工具:
    get_meeting_transcript / get_meeting_summary / list_meetings / search_meetings(關鍵字,⑥ 升級語意)

body: {"messages":[{"role","content"}...], "meeting_id":str|null, "language":"zh-Hant"}
  - 有 meeting_id → 提示 agent 以該場為「目前會議」;無 → 可跨會議(search/list)。
回傳(SSE): data:{"delta":"..."} ... data:[DONE]
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app import config, db, diagram, llm, rag
from app.auth import get_current_user

router = APIRouter(tags=["assistant"])

MAX_STEPS = 5   # 工具呼叫輪數上限(防迴圈)

TOOLS = [
    {"type": "function", "function": {
        "name": "get_meeting_transcript",
        "description": "取得指定會議的完整逐字稿(含說話者)。回答某場會議內容時用。",
        "parameters": {"type": "object", "properties": {
            "meeting_id": {"type": "string", "description": "會議 id"}}, "required": ["meeting_id"]}}},
    {"type": "function", "function": {
        "name": "get_meeting_summary",
        "description": "取得指定會議的結構化摘要(重點/決議/待辦)。",
        "parameters": {"type": "object", "properties": {
            "meeting_id": {"type": "string"}}, "required": ["meeting_id"]}}},
    {"type": "function", "function": {
        "name": "list_meetings",
        "description": "列出使用者所有會議(id/標題/時間/狀態)。需要先找出是哪場會議時用。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "search_meetings",
        "description": "跨所有會議做語意搜尋逐字稿,回傳相關片段與所屬會議。回答跨會議問題"
                       "(如某主題、待辦、某段時間的重點)時用。可用日期範圍限定。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "要找的內容(語意查詢)"},
            "date_from": {"type": "string", "description": "起始日期 YYYY-MM-DD(可選)"},
            "date_to": {"type": "string", "description": "結束日期 YYYY-MM-DD(可選)"},
            "tags": {"type": "array", "items": {"type": "string"},
                     "description": "只在帶有這些標籤的會議裡找(可選)。"
                                    "只能用系統提示中列出的既有標籤,不要自己發明。"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "draw_meeting_diagram",
        "description": "把某場會議的內容畫成圖表(流程圖/關係圖/時間軸/心智圖)。"
                       "使用者說「畫成流程圖」「整理成關係圖」「視覺化」時用。"
                       "**每次使用者要圖都要呼叫一次**:要換圖種就改 kind 再呼叫,"
                       "不要因為剛剛畫過就省略。"
                       "圖會直接顯示在畫面上,你不需要把圖的原始碼重複寫進回答裡。",
        "parameters": {"type": "object", "properties": {
            "meeting_id": {"type": "string",
                           "description": "會議 id。省略 = 目前/剛才在談的那場會議。"},
            "kind": {"type": "string", "enum": ["flow", "relation", "timeline", "mindmap"],
                     "description": "flow=流程圖(步驟/決策) relation=關係圖(人事物關聯) "
                                    "timeline=時間軸(里程碑) mindmap=心智圖(主題階層)。"
                                    "使用者沒指定就依內容挑最合適的。"},
            "focus": {"type": "string", "description": "只畫某個子主題(可選)"}}}}},
]

SYSTEM = (
    "你是使用者的個人會議助理。你可以呼叫工具查詢使用者的會議逐字稿與摘要來回答問題。\n"
    "規則:\n"
    "- 一律使用繁體中文(台灣用語)。\n"
    "- 根據工具查到的內容回答;查不到就說「找不到相關資訊」,不要編造。\n"
    "- 需要某場會議內容時,先用 list_meetings/search_meetings 找出 meeting_id,再取逐字稿或摘要。\n"
    "- 若某場會議「摘要尚未產生」,改用 get_meeting_transcript 取逐字稿來回答,不要因為沒有摘要就放棄。\n"
    "- **不要把 meeting_id 念給使用者聽**(那是內部識別碼)。要指稱某場會議時用它的標題,"
    "或用「這場會議」「上週那場」這種自然說法。\n"
    "- 回答精簡、切中重點,必要時條列。\n"
    "- 要圖表時一律呼叫 draw_meeting_diagram,**絕對不要自己在回答裡寫 Mermaid 原始碼**"
    "(App 不會把文字當成圖,使用者只會看到一堆看不懂的符號)。\n"
    "- 使用者接著說「再畫成關係圖」「換一種圖」時,指的是**同一場會議的另一張圖**:"
    "換個 kind 再呼叫一次工具就好,不要因為剛畫過就不呼叫,也不要回頭問是哪一場。\n"
    "- 畫完圖後,在回答裡帶到那場會議的標題,後續追問才接得上。"
)


async def _run_tool(name: str, args_str: str, user: str, events: list,
                    default_mid: str | None = None,
                    texts: tuple[str, ...] = ()) -> str:
    try:
        args = json.loads(args_str or "{}")
    except Exception:
        args = {}
    if name == "get_meeting_transcript":
        mid = args.get("meeting_id", "")
        if not await db.get_meeting(user, mid):
            return "找不到該會議"
        return (await db.get_transcript_text(mid)) or "(此會議尚無逐字稿)"
    if name == "get_meeting_summary":
        mid = args.get("meeting_id", "")
        s = await db.get_summary(user, mid)
        return json.dumps(s, ensure_ascii=False) if s else "(此會議尚無摘要)"
    if name == "list_meetings":
        ms = await db.list_meetings(user)
        return json.dumps([{"id": m["id"], "title": m["title"],
                            "created_at": m["created_at"], "status": m["status"],
                            "tags": m.get("tags", [])}
                           for m in ms], ensure_ascii=False)
    if name == "search_meetings":
        search = rag.hybrid_search if config.RAG_HYBRID else rag.semantic_search
        try:
            rows = await search(user, args.get("query", ""),
                                date_from=args.get("date_from"),
                                date_to=args.get("date_to"),
                                tags=args.get("tags"))
        except Exception:
            rows = await db.search_transcripts(user, args.get("query", ""))   # 兩側都掛才退回
        rows = [{k: v for k, v in r.items() if k != "distance"} for r in rows]
        return json.dumps(rows, ensure_ascii=False) if rows else "(找不到相關會議)"
    if name == "draw_meeting_diagram":
        # 連續要第二張圖時模型常常漏掉 meeting_id(工具往返不會留在 App 的對話歷史裡),
        # 與其反問使用者,不如依序退回:目前這場 → 最近一場。
        mid = args.get("meeting_id") or default_mid or ""
        if not mid:
            mid = await _resolve_mid(user, None, texts)
            if not mid:
                return "這個帳號還沒有任何會議,沒有東西可以畫"
        m = await db.get_meeting(user, mid)
        if m is None:
            return "找不到該會議"
        try:
            d = await diagram.build(user, mid, args.get("kind", "flow"), args.get("focus"))
        except Exception as e:
            return f"畫圖失敗:{e}"
        # 圖走自己的 SSE 事件直接給 App —— 不讓它回到 LLM 的上下文再被覆述一次
        # (那會浪費 token,而且 LLM 轉抄 Mermaid 很容易改壞語法)。
        # id:同一場會議在一次對話裡可能畫很多張,App 要能分辨而不是互相覆蓋
        events.append({"type": "diagram", "id": uuid4().hex[:12], "meeting_id": mid, **d})
        n = len([l for l in d["code"].splitlines() if l.strip()]) - 1
        msg = (f"已產生「{m['title']}」的 {d['kind']} 圖"
               f"(依據{'摘要' if d['source']=='summary' else '逐字稿'},約 {n} 行)"
               f"並顯示在使用者畫面上。請用一兩句話說明這張圖呈現了什麼(提到會議標題),"
               f"不要重複貼出原始碼。")
        if d.get("hint"):   # 沒摘要時一併提醒,否則使用者不會知道還有更準的畫法
            msg += f" 另外請告訴使用者:{d['hint']}"
        return msg
    return f"未知工具:{name}"


# --- 模型「宣稱畫好了」卻沒真的畫 —— server 端兜底 -------------------------
# 實測 qwen3.8 會直接寫「已把這場會議畫成關係圖,圖已顯示在畫面上」卻根本沒呼叫工具,
# 光靠系統提示勸不動。但補畫要**同時**滿足兩個條件,少一個就不補:
#   ① 使用者這句真的在要圖 —— 否則問「待辦有哪些」、回答裡出現「已完成系統流程圖的設計」
#                            就會莫名其妙冒出一張圖
#   ② 助理宣稱畫好了       —— 否則助理合理的反問(「要畫哪一場?」)會被一張圖蓋掉
_DIAGRAM_NOUN = re.compile(r"(流程圖|關係圖|關聯圖|心智圖|腦圖|時間軸|時程圖|架構圖|示意圖|圖表)")
# 含「畫」但與畫圖無關的詞,先挖掉再判斷,免得「計畫」「畫面」被當成要畫圖
_NOT_DRAW = re.compile(r"(計畫|企畫|畫面|動畫|漫畫|筆畫|畫質|畫素)")
# 沒提到圖的名詞也算在要圖的說法(接續上一張時很常見)。
# 刻意只收「張」不收「個」:張是圖片的量詞,「再給我一個重點」不該觸發。
_WANT_MORE = re.compile(r"(視覺化|再(來|畫|給我)?一?張|換一?張|另一?張)")
# 只是在問既有的那張圖,不是要新的
_ASK_ABOUT = re.compile(r"(是什麼|什麼意思|怎麼看|怎麼解讀|看不懂|哪一步|第幾步)")
# 宣稱畫好了的說法
_CLAIM_WORD = re.compile(r"(已|幫你|幫您|為您|完成|好了|畫好|畫出|做好|生成|產生|附上|顯示在|呈現|如下)")
# 「無法畫成流程圖」這種否定句不是宣稱
_CANNOT = re.compile(r"(無法|不能|沒辦法|失敗|不支援|抱歉|沒有足夠)")
# 切句時保留句尾標點,才判斷得出那一句是不是問句
_SENTENCE = re.compile(r"[^。\n！？!?；;]+[。\n！？!?；;]?")

_KIND_WORDS = [("關係圖", "relation"), ("關聯圖", "relation"), ("心智圖", "mindmap"),
               ("腦圖", "mindmap"), ("時間軸", "timeline"), ("時程", "timeline"),
               ("流程圖", "flow")]


def _wants_diagram(text: str) -> bool:
    """使用者這句是不是真的在要一張圖。"""
    t = _NOT_DRAW.sub("", text or "")
    if _ASK_ABOUT.search(t) and not _WANT_MORE.search(t):
        return False
    return bool(_DIAGRAM_NOUN.search(t) or _WANT_MORE.search(t))


def _claimed_drawn(text: str) -> bool:
    """助理是不是宣稱畫好了。

    一句一句看:同一句裡要同時有圖的名詞和「畫好了」這類說法才算,
    這樣「剛剛那張流程圖的第三步是…」只是提到圖,不會被當成宣稱。
    名詞在前(「關係圖畫好了!」)或在後(「已畫成關係圖」)都算 —— 舊版寫死了
    「宣稱詞必須在名詞之前」,漏掉前者。
    """
    for sent in _SENTENCE.findall(text or ""):
        if not _DIAGRAM_NOUN.search(sent) or _CANNOT.search(sent):
            continue
        if sent.rstrip().endswith(("?", "？")):   # 問句不是宣稱
            continue
        if _CLAIM_WORD.search(sent):
            return True
    return False


def _guess_kind(*texts: str) -> str:
    for t in texts:
        for word, kind in _KIND_WORDS:
            if word in (t or ""):
                return kind
    return "flow"


async def _resolve_mid(user: str, default_mid: str | None,
                       texts: tuple[str, ...] = ()) -> str:
    """要畫哪一場:目前這場 → 對話裡最近提到標題的那場 → 最新一場。

    中間那層是給「AI 助理」分頁用的 —— 那裡沒有 meeting_id,但使用者常常
    先問完某場會議才說「畫成流程圖」,直接取最新一場會畫錯會議。
    """
    if default_mid:
        return default_mid
    ms = await db.list_meetings(user)
    if not ms:
        return ""
    blob = "\n".join(t for t in texts if t)
    hits = [m for m in ms if (m.get("title") or "") and m["title"] in blob]
    # 標題互相包含時只留長的:提到「產品週會」不該被當成「週會」
    hits = [m for m in hits
            if not any(o is not m and m["title"] != o["title"] and m["title"] in o["title"]
                       for o in hits)]
    if hits:   # 同一輪提到多場就取最後提到的那場
        return max(hits, key=lambda m: blob.rfind(m["title"]))["id"]
    return ms[0]["id"]


async def _event_from_code(code: str, user: str, default_mid: str | None,
                           texts: tuple[str, ...] = ()) -> dict | None:
    """模型自己寫在回答裡的 Mermaid —— 語法過得了就直接當成圖送出去。"""
    kind = diagram.kind_of(code)
    if diagram.validate(code, kind):
        return None
    return {"type": "diagram", "id": uuid4().hex[:12],
            "meeting_id": await _resolve_mid(user, default_mid, texts),
            "kind": kind, "code": code, "source": "inline"}


class AssistantReq(BaseModel):
    messages: list[dict]
    meeting_id: str | None = None
    language: str | None = "zh-Hant"


def _sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@router.post("/assistant/chat")
async def assistant_chat(req: AssistantReq, user: str = Depends(get_current_user)):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sys = SYSTEM + (f"\n\n今天是 {today}。若使用者用相對時間(如「上週」「上個月5號」),"
                    f"請自行換算成 date_from/date_to(YYYY-MM-DD)傳給 search_meetings。")
    try:   # 把使用者用過的標籤注入 prompt,agent 才知道可以用哪些標籤縮小檢索範圍
        tg = await db.list_tags(user)
    except Exception:
        tg = []
    if tg:
        sys += ("\n\n這位使用者的會議標籤(括號內是會議數):"
                + "、".join(f"{t['tag']}({t['count']})" for t in tg[:30])
                + "。若使用者的問題明顯對應某個標籤(如「專案會議談了什麼」),"
                  "就把該標籤傳給 search_meetings 的 tags 參數以縮小範圍;"
                  "不確定或問題涵蓋全部時就不要傳。")
    if req.meeting_id:
        sys += (f"\n\n使用者目前正在看會議 id=「{req.meeting_id}」;"
                f"問「這場/本次會議」相關問題時,以此會議為準(可直接對它取逐字稿/摘要)。")
    messages = [{"role": "system", "content": sys}]
    messages += [{"role": m.get("role", "user"), "content": m.get("content", "")}
                 for m in req.messages]

    last_user = next((m.get("content", "") for m in reversed(req.messages)
                      if m.get("role") == "user"), "")
    # 依序排列的對話文字,給 _resolve_mid 找「最近提到哪一場會議的標題」
    convo = tuple(m.get("content", "") or "" for m in req.messages)

    async def gen():
        drew = False    # 這次請求有沒有真的送出圖
        said = ""       # 使用者實際看到的文字(已濾掉 mermaid 原始碼)
        try:
            for _ in range(MAX_STEPS):
                # 後端無關:llm.chat_stream 內部依 ollama/vllm 各自關 thinking + 帶 tools
                content = ""
                calls: list = []
                filt = diagram.FenceFilter()

                async def emit(parts):
                    nonlocal drew, said
                    for what, piece in parts:
                        if what == "text":
                            said += piece
                            yield _sse({"delta": piece})
                        else:   # 模型自己寫的 Mermaid:攔下來當圖,不要讓原始碼流出去
                            d = await _event_from_code(piece, user, req.meeting_id, convo)
                            if d:
                                drew = True
                                yield _sse(d)

                async for ev in llm.chat_stream(messages, tools=TOOLS, temperature=0.3):
                    if ev["type"] == "content":
                        content += ev["text"]
                        async for out in emit(filt.feed(ev["text"])):
                            yield out
                    elif ev["type"] == "tool_calls":
                        calls = ev["calls"]
                async for out in emit(filt.flush()):
                    yield out

                if not calls:
                    break   # 沒有工具呼叫 → content 就是最終答案(已串流)

                # 記錄 assistant 的 tool_calls,再逐一執行、把結果餵回(訊息格式依後端)
                messages.append(llm.assistant_tool_msg(content, calls))
                for c in calls:
                    events: list = []
                    result = await _run_tool(c["name"], c["arguments"], user, events,
                                             default_mid=req.meeting_id, texts=convo)
                    messages.append(llm.tool_result_msg(c, result))
                    for ev in events:       # 圖表等附加內容,獨立事件直接送給 App
                        drew = drew or ev.get("type") == "diagram"
                        yield _sse(ev)
            else:
                yield _sse({"delta": "\n(已達工具呼叫上限)"})   # 迴圈用盡仍沒收斂

            # 模型說「已經畫好了」卻沒真的畫 —— 補畫一張,不然 App 只會收到一句空話。
            # 兩個條件都要成立(使用者真的在要圖 + 助理宣稱畫好了),少一個就不補。
            if not drew and _wants_diagram(last_user) and _claimed_drawn(said):
                events: list = []
                args = json.dumps({"kind": _guess_kind(last_user, said)})
                why = await _run_tool("draw_meeting_diagram", args, user, events,
                                      default_mid=req.meeting_id, texts=convo)
                for ev in events:
                    drew = True
                    yield _sse(ev)
                if not drew:   # 補畫也失敗:寧可說明白,也不要留下一句「畫好了」卻沒有圖
                    yield _sse({"delta": f"\n\n(圖沒有畫出來:{why})"})
        except Exception as ex:
            yield _sse({"error": str(ex)})
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
