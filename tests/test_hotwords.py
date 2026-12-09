"""熱詞(ASR context biasing)的純函式測試 —— 不碰 GPU / LLM / DB。

端到端的辨識效果不在這裡驗,那是 eval/asr_hotwords 的事。這裡只保證
「使用者打進來的字串 → 送給模型的 context」這段轉換不會出錯。
"""
from __future__ import annotations

import pytest

from app import nano_asr
from app.db import (HOTWORD_MAX_LEN, HOTWORD_MAX_N, dump_hotwords, hotword_context,
                    load_hotwords, merge_hotwords, norm_hotwords)


# --- norm_hotwords ---
@pytest.mark.parametrize("raw,want", [
    (["社家署", "心口司"], ["社家署", "心口司"]),
    (None, []),
    ([], []),
    (["  社家署  "], ["社家署"]),                 # 去前後空白
    (["", "   ", "社家署"], ["社家署"]),           # 去空字串
    (["社家署", "社家署"], ["社家署"]),             # 去重
    (["PhotoDNA", "photodna"], ["PhotoDNA"]),    # 去重不分大小寫,保留先出現的寫法
    (["社家署", None, "心口司"], ["社家署", "心口司"]),   # None 不能變成字串 "None"
    ([123, "心口司"], ["123", "心口司"]),          # 數字轉字串
    ([{"a": 1}, "心口司"], ["心口司"]),             # 非純量直接丟掉
])
def test_norm_hotwords(raw, want):
    assert norm_hotwords(raw) == want


def test_norm_hotwords_限長():
    long = "詞" * (HOTWORD_MAX_LEN + 20)
    assert norm_hotwords([long]) == ["詞" * HOTWORD_MAX_LEN]


def test_norm_hotwords_限量():
    many = [f"詞{i}" for i in range(HOTWORD_MAX_N + 50)]
    out = norm_hotwords(many)
    assert len(out) == HOTWORD_MAX_N
    assert out[0] == "詞0"           # 保留順序,砍尾巴不是砍頭


def test_norm_hotwords_保留順序():
    assert norm_hotwords(["丙", "甲", "乙"]) == ["丙", "甲", "乙"]


# --- dump / load ---
def test_dump_load_往返():
    ws = ["社家署", "PhotoDNA", "心口司"]
    assert load_hotwords(dump_hotwords(ws)) == ws


def test_dump_空清單存成空字串():
    # 不存 "[]":欄位預設值就是空字串,少一種要特判的形狀
    assert dump_hotwords([]) == ""
    assert dump_hotwords(None) == ""


@pytest.mark.parametrize("raw", ["", None, "不是 json", "{}", "123", '"字串"'])
def test_load_髒資料一律當空清單(raw):
    # 壞掉的欄位不該讓整個會議查詢炸掉
    assert load_hotwords(raw) == []


def test_load_接受已經是清單的輸入():
    assert load_hotwords(["社家署", "社家署"]) == ["社家署"]


# --- merge_hotwords ---
def test_merge_會議層排前面():
    assert merge_hotwords(["使用者詞"], ["會議詞"]) == ["會議詞", "使用者詞"]


def test_merge_去重以會議層寫法為準():
    # 使用者層存的是小寫,這場特地打了大寫 → 聽使用者這次的
    assert merge_hotwords(["photodna"], ["PhotoDNA"]) == ["PhotoDNA"]


@pytest.mark.parametrize("u,m,want", [
    (None, None, []),
    ([], [], []),
    (["甲"], None, ["甲"]),
    (None, ["乙"], ["乙"]),
])
def test_merge_空值(u, m, want):
    assert merge_hotwords(u, m) == want


# --- hotword_context ---
def test_context_用頓號串起來():
    assert hotword_context(["社家署", "心口司"]) == "社家署、心口司"


@pytest.mark.parametrize("ws", [None, [], ["", "  "]])
def test_context_沒有熱詞時回空字串(ws):
    # 呼叫端靠「空字串」決定走 transcriptions 還是 chat 端點,不能回 "、" 之類的東西
    assert hotword_context(ws) == ""


# --- nano 的熱詞解析 ---
def test_nano_沿用全域預設(monkeypatch):
    monkeypatch.setattr(nano_asr.config, "NANO_HOTWORDS", ["預設詞"])
    assert nano_asr._resolve_hotwords(None) == ["預設詞"]


def test_nano_這場的熱詞蓋過全域(monkeypatch):
    monkeypatch.setattr(nano_asr.config, "NANO_HOTWORDS", ["預設詞"])
    assert nano_asr._resolve_hotwords(["本場詞"]) == ["本場詞"]


def test_nano_明確給空清單等於不帶熱詞(monkeypatch):
    # 傳 [] 是「這場不要熱詞」,不該被全域預設補回來
    monkeypatch.setattr(nano_asr.config, "NANO_HOTWORDS", ["預設詞"])
    assert nano_asr._resolve_hotwords([]) is None


@pytest.mark.parametrize("ws", [[], ["", "   "]])
def test_nano_沒有熱詞時回_None(ws, monkeypatch):
    # funasr 對 None/空清單會省略整段「上下文資訊」,等於回到原本的 prompt
    monkeypatch.setattr(nano_asr.config, "NANO_HOTWORDS", [])
    assert nano_asr._resolve_hotwords(ws) is None


def test_nano_過濾空白詞(monkeypatch):
    monkeypatch.setattr(nano_asr.config, "NANO_HOTWORDS", [])
    assert nano_asr._resolve_hotwords(["社家署", "", "  ", " 心口司 "]) == ["社家署", "心口司"]
