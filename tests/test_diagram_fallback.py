"""畫圖兜底的判斷邏輯 —— 純函式測試,不碰 GPU / LLM / 資料庫,一秒內跑完。

對應三個實際踩到的漏洞:
  ① 使用者沒要圖,助理回答裡剛好提到圖 → 舊版會莫名其妙冒出一張圖
  ② 助理說「關係圖畫好了!」(名詞在宣稱詞前面) → 舊版的正規表示式漏掉
  ③ 沒指定會議時只會取最新一場 → 在「AI 助理」分頁會畫錯會議

執行:pytest tests/test_diagram_fallback.py
"""
import asyncio

import pytest

from app import assistant
from app.assistant import _claimed_drawn, _guess_kind, _resolve_mid, _wants_diagram


# --- ① 使用者這句是不是真的在要圖 ---------------------------------------
@pytest.mark.parametrize("text", [
    "幫我畫流程圖",
    "畫一張關係圖",
    "再畫成關係圖",
    "把這場會議整理成心智圖",
    "換成時間軸看看",
    "這場會議的關係圖",
    "視覺化一下",
    "再來一張",
    "能不能幫我畫個流程圖?",
])
def test_wants_diagram_yes(text):
    assert _wants_diagram(text) is True


@pytest.mark.parametrize("text", [
    "這場會議的待辦事項有哪些?",
    "會議重點是什麼?",
    "下一季的計畫是什麼",          # 「計畫」含畫,但不是要畫圖
    "畫面上看不到東西",            # 「畫面」同理
    "流程圖的第三步是什麼?",        # 只是在問既有的圖
    "剛剛那張關係圖怎麼看?",
    "再給我一個重點",              # 「一個」不是圖的量詞
    "幫我摘要這場會議",
])
def test_wants_diagram_no(text):
    assert _wants_diagram(text) is False


# --- ② 助理是不是宣稱畫好了 ----------------------------------------------
@pytest.mark.parametrize("text", [
    "關係圖畫好了!",                       # 名詞在前 —— 舊版漏掉
    "流程圖已經完成,請看畫面。",
    "心智圖如下:",
    "已幫你把這場會議畫成關係圖。",          # 名詞在後 —— 舊版抓得到
    "已把「產品週會」的內容換成關係圖。",
    "時間軸生成好了,呈現在畫面上。",
    "好的,流程圖產生完成。",
])
def test_claimed_yes(text):
    assert _claimed_drawn(text) is True


@pytest.mark.parametrize("text", [
    "要畫哪一場會議的流程圖呢?",            # 反問,不是宣稱
    "你想看流程圖還是關係圖?",
    "這場會議沒有摘要,無法畫成流程圖。",     # 否定句
    "抱歉,目前不支援甘特圖。",
    "上次那張流程圖的第三步是確認需求。",     # 只是提到
    "已完成逐字稿整理。",                   # 有宣稱詞但沒有圖
    "",
])
def test_claimed_no(text):
    assert _claimed_drawn(text) is False


def test_claim_needs_same_sentence():
    """宣稱詞與圖的名詞要在同一句;跨句不算。"""
    assert _claimed_drawn("摘要已經完成。你想看流程圖嗎?") is False


# --- 兩個條件要同時成立才補畫 --------------------------------------------
def test_fallback_needs_both():
    user, reply = "這場會議的待辦事項有哪些?", "已完成系統流程圖的設計,負責人是小王。"
    assert _claimed_drawn(reply) is True      # 助理這句確實像宣稱
    assert _wants_diagram(user) is False      # 但使用者沒有要圖
    assert not (_wants_diagram(user) and _claimed_drawn(reply))


# --- 圖種判斷 -------------------------------------------------------------
@pytest.mark.parametrize("text,kind", [
    ("幫我畫關係圖", "relation"),
    ("畫關聯圖", "relation"),
    ("來張心智圖", "mindmap"),
    ("整理成時間軸", "timeline"),
    ("畫流程圖", "flow"),
    ("隨便畫一張", "flow"),       # 認不出來就退回流程圖
])
def test_guess_kind(text, kind):
    assert _guess_kind(text) == kind


# --- ③ 要畫哪一場會議 -----------------------------------------------------
MEETINGS = [{"id": "m3", "title": "產品週會"},      # 最新一場在前
            {"id": "m2", "title": "週會"},
            {"id": "m1", "title": "技術討論"}]


@pytest.fixture
def meetings(monkeypatch):
    async def _fake(user):
        return MEETINGS
    monkeypatch.setattr(assistant.db, "list_meetings", _fake)


def _mid(default, *texts):
    return asyncio.run(_resolve_mid("u", default, tuple(texts)))


def test_mid_prefers_current(meetings):
    assert _mid("cur", "聊到技術討論") == "cur"


def test_mid_falls_back_to_mentioned_title(meetings):
    assert _mid(None, "技術討論那場在談什麼", "幫我畫流程圖") == "m1"


def test_mid_prefers_longer_title(meetings):
    """「產品週會」不該被當成「週會」。"""
    assert _mid(None, "產品週會的結論是什麼", "畫成關係圖") == "m3"


def test_mid_short_title_still_matches(meetings):
    assert _mid(None, "週會聊了什麼", "畫成關係圖") == "m2"


def test_mid_uses_last_mentioned(meetings):
    assert _mid(None, "先看技術討論", "再看週會", "畫成流程圖") == "m2"


def test_mid_falls_back_to_latest(meetings):
    assert _mid(None, "幫我畫流程圖") == "m3"


def test_mid_empty_when_no_meetings(monkeypatch):
    async def _none(user):
        return []
    monkeypatch.setattr(assistant.db, "list_meetings", _none)
    assert _mid(None, "畫流程圖") == ""
