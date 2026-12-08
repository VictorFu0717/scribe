#!/usr/bin/env python
"""ASR 熱詞(context biasing)評測:同一組音檔,比較「有沒有給熱詞」的辨識差異。

為什麼需要這支:Qwen3-ASR 原生支援 context(放進 system message),但專案目前走的
``/v1/audio/transcriptions`` 端點吃不到 —— qwen-asr 的 ``get_generation_prompt()``
收了 ``request_prompt`` 卻從頭到尾沒用它,組出來的 prompt 連 system role 都沒有。
要餵熱詞得改走 ``/v1/chat/completions``。這支就是用來量化「改過去值不值得」。

用法(需要 Qwen3-ASR 的 vLLM 服務已經起來):
    .venv/bin/python eval/asr_hotwords/run_eval.py
    .venv/bin/python eval/asr_hotwords/run_eval.py --conds A B1 --json out.json

條件:
    A   現行路徑: /v1/audio/transcriptions,完全沒有 context
    B0  /v1/chat/completions + 空 system  —— 控制組,用來確認增益來自 context
                                            內容而不是來自換端點
    B1  /v1/chat/completions + 20 個熱詞
    B2  /v1/chat/completions + 20 熱詞 + 60 誘餌 —— 熱詞表灌大會不會開始亂套
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 比對前把兩邊都轉成簡體。為什麼不轉繁:s2twp 對「云/雲」這類一簡對多繁的字會依
# 上下文猜,猜錯就把「子云系统」判成沒命中 —— 那是正規化的鍋,不是模型的鍋。
# 往簡體收斂是多對一,不會製造假陰性。
try:
    import opencc
    _T2S = opencc.OpenCC("t2s")
except Exception:                                    # 沒裝 opencc 就原樣比(簡繁混會失真)
    _T2S = None
    print("[warn] 沒有 opencc,簡繁差異會被算成錯誤", file=sys.stderr)

_PUNCT = re.compile(r"[\s，。、；：！？,.;:!?「」『』《》（）()　]")


def clean_qwen(raw: str) -> str:
    """剝掉 vLLM 夾帶的模板標記(與 app/models.py 的 clean_qwen 同步)。"""
    if not raw:
        return ""
    if "<asr_text>" in raw:
        raw = raw.split("<asr_text>", 1)[1]
    return re.sub(r"<[^>]*>", "", raw).strip()


def norm(text: str) -> str:
    t = clean_qwen(text)
    if _T2S is not None:
        t = _T2S.convert(t)
    return _PUNCT.sub("", t)


def cer(ref: str, hyp: str) -> float:
    """字元錯誤率 = 編輯距離 / 參考長度。"""
    m, n = len(ref), len(hyp)
    if m == 0:
        return 0.0 if n == 0 else 1.0
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ref[i - 1] != hyp[j - 1]))
        prev = cur
    return prev[n] / m


# --- 兩條 ASR 路徑 ---
def asr_transcriptions(base: str, model: str, wav: Path, timeout: float) -> str:
    """現行 production 路徑。這個端點收 prompt 欄位但 qwen-asr 不會用,故無法餵熱詞。"""
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n").encode()
    body += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
             f"Content-Type: audio/wav\r\n\r\n").encode() + wav.read_bytes() + b"\r\n"
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(f"{base}/v1/audio/transcriptions", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r).get("text", "")


def asr_chat(base: str, model: str, wav: Path, context: str, timeout: float) -> str:
    """走 chat 端點,熱詞放 system message —— Qwen3-ASR 原生的 context 位置。"""
    url = "data:audio/wav;base64," + base64.b64encode(wav.read_bytes()).decode()
    body = {"model": model, "temperature": 0, "max_tokens": 256,
            "messages": [{"role": "system", "content": context},
                         {"role": "user",
                          "content": [{"type": "audio_url", "audio_url": {"url": url}}]}]}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:9000", help="Qwen3-ASR vLLM 服務位址")
    ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--conds", nargs="+", default=["A", "B0", "B1", "B2"],
                    choices=["A", "B0", "B1", "B2"])
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--json", help="把逐句結果另存成 JSON")
    args = ap.parse_args()

    c = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    hot, decoy = c["hotwords"], c["decoys"]
    items = [it for it in c["items"] if it.get("enabled", True)]
    skipped = [it["id"] for it in c["items"] if not it.get("enabled", True)]

    runners = {
        "A":  ("A 無熱詞(現行端點)", lambda w: asr_transcriptions(args.base, args.model, w, args.timeout)),
        "B0": ("B0 chat/空 system",  lambda w: asr_chat(args.base, args.model, w, "", args.timeout)),
        "B1": (f"B1 熱詞{len(hot)}",   lambda w: asr_chat(args.base, args.model, w, "、".join(hot), args.timeout)),
        "B2": (f"B2 熱詞{len(hot)}+誘餌{len(decoy)}",
               lambda w: asr_chat(args.base, args.model, w, "、".join(hot + decoy), args.timeout)),
    }
    conds = [runners[k] for k in args.conds]
    # 誤插入只看 2 字以上的詞:單字詞(如「云」)在中文裡太容易自然出現,會製造假陽性
    watch = [t for t in hot + decoy if len(norm(t)) >= 2]

    rows = []
    for it in items:
        wav = HERE / "wav" / f"{it['id']}.wav"
        ref = norm(it["text"])
        rec = {k: it[k] for k in ("id", "group", "text", "terms")}
        rec["out"] = {}
        for name, fn in conds:
            t0 = time.time()
            raw = fn(wav)
            h = norm(raw)
            rec["out"][name] = {
                "raw": raw, "norm": h, "cer": cer(ref, h),
                "hit": [t for t in it["terms"] if norm(t) in h],
                "false": [t for t in watch if norm(t) in h and norm(t) not in ref],
                "sec": round(time.time() - t0, 3),
            }
        rows.append(rec)
        print(f"  {it['id']} ok", flush=True)

    tgt = [r for r in rows if r["group"] == "target"]
    ctl = [r for r in rows if r["group"] == "control"]
    tot = sum(len(r["terms"]) for r in tgt)
    names = [n for n, _ in conds]
    w = max(len(n) for n in names) + 2

    print(f"\n=== 目標組 {len(tgt)} 句 / {tot} 個術語 ===")
    for n in names:
        hit = sum(len(r["out"][n]["hit"]) for r in tgt)
        ce = sum(r["out"][n]["cer"] for r in tgt) / len(tgt)
        sec = sum(r["out"][n]["sec"] for r in tgt) / len(tgt)
        print(f"  {n:<{w}} 術語命中 {hit:3}/{tot} ({hit / tot:6.1%})   CER {ce:7.2%}   {sec:.2f}s/句")

    print(f"\n=== 對照組 {len(ctl)} 句(完全不含術語,測誤插入)===")
    for n in names:
        fp = sum(len(r["out"][n]["false"]) for r in ctl)
        ce = sum(r["out"][n]["cer"] for r in ctl) / len(ctl)
        print(f"  {n:<{w}} 誤插入 {fp:3}   CER {ce:7.2%}")

    if len(names) >= 2:
        a, b = names[0], names[-1]
        print(f"\n=== 逐詞 {a} → {b} ===")
        for r in tgt:
            for t in r["terms"]:
                ha, hb = t in r["out"][a]["hit"], t in r["out"][b]["hit"]
                tag = {(0, 0): "✗✗ 都錯", (0, 1): "✗→✓ 救回",
                       (1, 0): "✓→✗ 弄壞", (1, 1): "✓✓ 都對"}[(int(ha), int(hb))]
                print(f"  {r['id']}  {t:<12} {tag}")

    if skipped:
        print(f"\n(略過停用的句子:{', '.join(skipped)} —— 原因見 corpus.json)")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"逐句結果 → {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
