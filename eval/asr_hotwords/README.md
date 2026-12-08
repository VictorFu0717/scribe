# ASR 熱詞(context biasing)評測

量化一件事:**給 Qwen3-ASR 一份專有名詞清單,辨識會不會變準,以及會不會開始亂套。**

## 為什麼需要這組測試

專案目前走 `/v1/audio/transcriptions`,這條路**餵不進熱詞**:端點雖然收 `prompt`
欄位,但 qwen-asr 的 `get_generation_prompt()`（`qwen_asr/core/vllm_backend/qwen3_asr.py`）
拿了 `request_prompt` 卻從頭到尾沒用,組出來的 prompt 連 system role 都沒有。

Qwen3-ASR 原生的 context 位置是 **system message**(`qwen_asr/inference/qwen3_asr.py`
的 `_build_messages`),所以要餵熱詞必須改走 `/v1/chat/completions`。

這組測試就是用來回答「改過去值不值得」。

> 順帶一提:`app/config.py` 的 `NANO_HOTWORDS` 目前是**空轉的**。
> `app/nano_asr.py` 把它當 kwarg 傳給 funasr,但 `FunASRNanoVLLM.generate()`
> 的簽名裡沒有 `hotwords`(也沒有 `language`),兩個都掉進 `**kwargs` 被丟掉。
> 預覽那條要餵熱詞,得改用它真正吃的 `prompt=` 參數。

## 怎麼跑

需要 Qwen3-ASR 的 vLLM 服務已經起來(預設 `http://localhost:9000`)。

```bash
.venv/bin/python eval/asr_hotwords/run_eval.py
.venv/bin/python eval/asr_hotwords/run_eval.py --conds A B1 --json out.json
```

四個條件:

| | 路徑 | context |
|---|---|---|
| A | `/v1/audio/transcriptions` | 無(= 現行 production) |
| B0 | `/v1/chat/completions` | 空 system(控制組) |
| B1 | `/v1/chat/completions` | 20 個熱詞 |
| B2 | `/v1/chat/completions` | 20 熱詞 + 60 誘餌 |

**B0 是關鍵的控制組**:它和 A 的差別只有端點。如果 B1 贏 A 但 B0 和 A 打平,
就能確定增益來自 context 內容,不是來自換端點。

## 基準線(2026-12-08,Qwen3-ASR-1.7B)

目標組 11 句 / 19 個術語;對照組 6 句完全不含術語。

| 條件 | 術語命中 | CER | 誤插入(對照組) |
|---|---|---|---|
| A 無熱詞 | 9/19 (47.4%) | 10.20% | 0 |
| B0 空 system | 9/19 (47.4%) | 10.20% | 0 |
| **B1 熱詞 20** | **17/19 (89.5%)** | **4.08%** | **0** |
| B2 熱詞 20+誘餌 60 | 18/19 (94.7%) | 4.51% | 0 |

結論:

- **熱詞有效**,術語命中 47% → 90%,CER 砍掉六成。救回 9 個詞、弄壞 0 個。
- **沒有幻覺代價**。誘餌裡刻意放了和對照組句子發音相近的詞(社區家庭 / 號碼 /
  雜物 / 派去),熱詞表灌到 80 個,誤插入仍是 0,CER 只從 4.08% 微升到 4.51%。
- **沒有延遲代價**,帶不帶熱詞都是 0.12 秒/句。
- 控制組 B0 與 A 幾乎完全相同(17 句只有 1 句輸出不同),增益確實來自 context。

還是救不回來的:`陳瑀蕎`(罕見人名,聽成「陈宇桥」)。

## 限制 —— 看數字前先讀這段

1. **音檔是 TTS 合成的,不是真實錄音。** 乾淨、單人、無口音、無交談重疊、無背景
   噪音。真實會議更難。這組數字能證明「機制有效」,**不能**拿來預測你的會議會
   進步幾個百分點。要那個答案,得用真實錄音另外建一組。
2. **樣本小**(17 句 / 19 個術語),誤差區間寬。單一條件差個一兩個詞不要當真。
3. **只涵蓋定稿路徑(Qwen3-ASR)**,即時預覽的 Fun-ASR-Nano 沒測。
4. `t10` 已停用:TTS 根本沒唸出 `PhotoDNA`(聽起來像「或對」),音檔本身就錯。
   原因寫在 `corpus.json` 的 `disabled_reason`。
5. 語料裡的人名(`林昱廷`、`陳瑀蕎`)是**虛構的**,只為了測罕見人名。

## 檔案

| 檔案 | 用途 |
|---|---|
| `corpus.json` | 語料:18 句、20 熱詞、60 誘餌 |
| `wav/` | 16kHz 單聲道音檔,已進 repo 以保證基準線可比 |
| `run_eval.py` | 評測主程式(只需 stdlib + opencc) |
| `gen_audio.py` | 用 Kokoro TTS 重產音檔(平常不用跑,見檔內說明) |

比對前兩邊都轉**簡體**再算 CER。往簡體收斂是多對一,不會製造假陰性;反過來
轉繁會踩到「云/雲」這種一簡對多繁的歧義,把對的答案判成錯。
