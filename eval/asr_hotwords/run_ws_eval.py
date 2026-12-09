#!/usr/bin/env python
"""熱詞評測(即時鏈路版):同一批音檔走真實 WebSocket,只差會議有沒有設熱詞。

和 ``run_eval.py`` 的分工:

* ``run_eval.py``    直接打 Qwen3-ASR 的 vLLM 端點 —— 只量**定稿**,不經過本專案的程式。
* ``run_ws_eval.py`` 走 ``/ws/asr`` —— 量的是**實際出貨的那條路**:VAD 切段、
  Fun-ASR-Nano 即時預覽(``tentative``)、Qwen3-ASR 定稿(``final``),
  熱詞由 server 自己從 DB 讀出來合併。兩個引擎分開計分。

為什麼需要這支:nano 的熱詞走的是 funasr ``generate(hotwords=...)``,和定稿那條
(system message)完全不同的機制,必須分開量。而且這支同時驗證了「熱詞真的有從
DB 流到兩個引擎」—— 單元測試測不到這段。

用法(server 要已經起來,且 ``STREAM_BACKEND=nano``):

    .venv/bin/python eval/asr_hotwords/run_ws_eval.py --base http://localhost:8005
    .venv/bin/python eval/asr_hotwords/run_ws_eval.py --json out.json

會建兩場測試會議(A 無熱詞 / B 有熱詞),跑完**一定會刪掉**(finally)。
預設掛在一個不存在的使用者 id 底下,不會碰到任何真實帳號的資料。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from run_eval import cer, norm                      # noqa: E402  同一套正規化 / CER
from app.auth import make_jwt                       # noqa: E402

import websockets                                   # noqa: E402

STRIDE_BYTES = 9600 * 2        # 600ms @16k PCM16,與 config.CHUNK_STRIDE 對齊


def load_corpus():
    c = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    items = [it for it in c["items"] if it.get("enabled", True)]
    watch = [t for t in c["hotwords"] + c["decoys"] if len(norm(t)) >= 2]
    return c["hotwords"], items, watch


def pcm16(wav: Path) -> bytes:
    with wave.open(str(wav), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise SystemExit(f"{wav.name} 不是 16k 單聲道 PCM16")
        return w.readframes(w.getnframes())


class Api:
    def __init__(self, base: str, token: str):
        self.base, self.hdr = base.rstrip("/"), {
            "Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def __call__(self, method: str, path: str, body=None):
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=self.hdr, method=method)
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
        return json.loads(raw) if raw else None


async def run_one(wsurl: str, token: str, mid: str, wav: Path, timeout: float) -> dict:
    """送一個音檔,回 {preview, final, nsegs}。

    preview 取「定稿接手前最後一次非空 tentative」。注意 nano 每次重解的是
    **目前這段**的完整視窗,所以 VAD 一旦把句子切成兩段,這裡就只拿得到後半段
    —— nsegs > 1 的句子不能拿來比 nano,呼叫端要排除。
    """
    last_tent, final_txt, nsegs = "", "", 0
    async with websockets.connect(f"{wsurl}?token={token}", max_size=None) as ws:
        await ws.send(json.dumps({"type": "config", "meeting_id": mid,
                                  "diarization": False}, ensure_ascii=False))

        async def reader():
            nonlocal last_tent, final_txt, nsegs
            async for m in ws:
                e = json.loads(m)
                t = e.get("type")
                if t == "partial":
                    if e.get("tentative"):
                        last_tent = e["tentative"]
                elif t == "final":
                    final_txt, nsegs = e.get("text", ""), len(e.get("segments", []))
                    return
                elif t == "error":
                    print(f"   [err] {e.get('detail')}", flush=True)

        task = asyncio.create_task(reader())
        data = pcm16(wav)
        for i in range(0, len(data), STRIDE_BYTES):
            await ws.send(data[i:i + STRIDE_BYTES])
            await asyncio.sleep(0.02)          # 不用真的即時,但別一次灌爆佇列
        await ws.send(json.dumps({"type": "end"}))
        try:
            await asyncio.wait_for(task, timeout=timeout)
        except asyncio.TimeoutError:
            print("   [timeout]", flush=True)
            task.cancel()
    return {"preview": last_tent, "final": final_txt, "nsegs": nsegs}


def score(item, text, watch):
    ref, hyp = norm(item["text"]), norm(text)
    return {"raw": text, "norm": hyp, "cer": cer(ref, hyp),
            "hit": [t for t in item["terms"] if norm(t) in hyp],
            "false": [t for t in watch if norm(t) in hyp and norm(t) not in ref]}


def report(rows, hot):
    """nano 只看單段句子(見 run_one 的說明);定稿是整句重組的,不受切段影響。"""
    split = [r["id"] for r in rows if max(r["A"]["nsegs"], r["B"]["nsegs"]) > 1]
    usable = {"nano": [r for r in rows if r["id"] not in split], "qwen": rows}

    for engine, label in (("nano", "nano 即時預覽"), ("qwen", "Qwen 定稿")):
        tgt = [r for r in usable[engine] if r["group"] == "target"]
        ctl = [r for r in usable[engine] if r["group"] == "control"]
        tot = sum(len(r["terms"]) for r in tgt)
        print(f"\n=== {label} ===")
        print(f"  目標組 {len(tgt)} 句 / {tot} 個術語")
        for cond, cname in (("A", "無熱詞"), ("B", f"熱詞{len(hot)}")):
            hit = sum(len(r[cond][engine]["hit"]) for r in tgt)
            ce = sum(r[cond][engine]["cer"] for r in tgt) / len(tgt)
            print(f"    {cname:<9} 命中 {hit:3}/{tot} ({hit / tot:6.1%})   CER {ce:7.2%}")
        print(f"  對照組 {len(ctl)} 句(完全不含術語,測誤插入)")
        for cond, cname in (("A", "無熱詞"), ("B", f"熱詞{len(hot)}")):
            fp = sum(len(r[cond][engine]["false"]) for r in ctl)
            ce = sum(r[cond][engine]["cer"] for r in ctl) / len(ctl)
            print(f"    {cname:<9} 誤插入 {fp:3}   CER {ce:7.2%}")

    print("\n=== nano 逐詞 無熱詞 → 有熱詞 ===")
    for r in usable["nano"]:
        if r["group"] != "target":
            continue
        for t in r["terms"]:
            a, b = t in r["A"]["nano"]["hit"], t in r["B"]["nano"]["hit"]
            tag = {(0, 0): "✗✗ 都錯", (0, 1): "✗→✓ 救回",
                   (1, 0): "✓→✗ 弄壞", (1, 1): "✓✓ 都對"}[(int(a), int(b))]
            print(f"  {r['id']}  {t:<12} {tag}")

    if split:
        print(f"\n(nano 統計已排除被 VAD 切成多段的句子:{', '.join(split)} —— "
              f"預覽只拿得到最後一段,不是模型的問題)")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8005", help="scribe server 位址")
    ap.add_argument("--user", default="hotword-eval",
                    help="測試會議掛在哪個 user id 底下(預設是不存在的使用者,"
                         "確保使用者層熱詞為空)")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--json", help="把逐句結果另存成 JSON")
    args = ap.parse_args()

    hot, items, watch = load_corpus()
    token = make_jwt(args.user, args.user)
    api = Api(args.base, token)
    wsurl = args.base.replace("https://", "wss://").replace("http://", "ws://") + "/ws/asr"

    mids = {"A": api("POST", "/meetings", {"title": "熱詞評測-A-無熱詞"})["id"],
            "B": api("POST", "/meetings", {"title": "熱詞評測-B-有熱詞",
                                           "hotwords": hot})["id"]}
    print(f"測試會議 A={mids['A']} B={mids['B']}", flush=True)
    if api("GET", f"/meetings/{mids['B']}")["hotwords"] != hot:
        raise SystemExit("熱詞沒有正確存進會議,先檢查 PATCH/POST /meetings")

    rows = []
    try:
        for it in items:
            rec = {k: it[k] for k in ("id", "group", "text", "terms")}
            for cond in ("A", "B"):
                r = await run_one(wsurl, token, mids[cond], HERE / "wav" / f"{it['id']}.wav",
                                  args.timeout)
                rec[cond] = {"nano": score(it, r["preview"], watch),
                             "qwen": score(it, r["final"], watch), "nsegs": r["nsegs"]}
            rows.append(rec)
            print(f"  {it['id']} ok  segs={rec['A']['nsegs']}/{rec['B']['nsegs']}", flush=True)
    finally:
        for cond, mid in mids.items():
            try:
                api("DELETE", f"/meetings/{mid}")
                print(f"已刪除測試會議 {cond}", flush=True)
            except Exception as e:                       # 刪不掉要讓人看見,否則會留垃圾
                print(f"[warn] 測試會議 {cond} ({mid}) 刪除失敗,請手動清除: {e}", flush=True)

    report(rows, hot)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"\n逐句結果 → {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
