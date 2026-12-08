#!/usr/bin/env python
"""用 Kokoro-82M 本機 TTS 重新產生 wav/ 下的評測音檔。

平常不用跑 —— 音檔已經進 repo,就是為了讓基準線可比較。TTS 換版本或換聲音,
辨識難度就變了,舊數字跟新數字不能放在一起看。只有在「要擴充語料」或
「要換更強的 TTS(例如唸得出英文縮寫,好把 t10 救活)」時才重產,而且重產後
要把 corpus.json 的 voice 欄位改掉,並重新量一次 baseline 寫回 README。

Kokoro 的相依(torch / misaki[zh] / jieba)跟專案本身無關,**不要裝進專案的 .venv**,
那會汙染正在跑 server 的環境。開一個獨立的 venv:

    python3 -m venv /tmp/tts && /tmp/tts/bin/pip install \
        torch --index-url https://download.pytorch.org/whl/cpu
    /tmp/tts/bin/pip install kokoro "misaki[zh]" soundfile
    /tmp/tts/bin/python eval/asr_hotwords/gen_audio.py

(系統若沒有 python3-venv,可先 `pip install --target <dir> virtualenv` 繞過 ensurepip。)

另外需要 ffmpeg:Kokoro 輸出 24kHz,ASR 要 16kHz 單聲道。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    try:
        import numpy as np
        import soundfile as sf
        from kokoro import KPipeline
    except ImportError as e:
        print(f"缺少 TTS 相依({e.name})。請照 docstring 開獨立 venv 安裝,"
              f"不要裝進專案的 .venv。", file=sys.stderr)
        return 1

    c = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    voice = c.get("voice", "zf_xiaoxiao")
    sr = c.get("sample_rate", 16000)
    out_dir = HERE / "wav"
    out_dir.mkdir(exist_ok=True)

    pipe = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M")
    for it in c["items"]:
        chunks = [a for _, _, a in pipe(it["text"], voice=voice)]
        audio = np.concatenate([x.numpy() if hasattr(x, "numpy") else x for x in chunks])
        raw = out_dir / f"{it['id']}_raw.wav"
        final = out_dir / f"{it['id']}.wav"
        sf.write(raw, audio, 24000)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw),
                        "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(final)], check=True)
        os.remove(raw)
        print(f"{it['id']}  {len(audio) / 24000:5.2f}s  {it['text'][:30]}")

    print("\n重產完畢。記得重新量 baseline 並更新 README.md 的數字 —— "
          "不同 TTS 產出的難度不同,舊數字已經不可比。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
