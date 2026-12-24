# Fjord

[English](README.md) · [實驗方法](docs/benchmarks.md) · [MIT](LICENSE)

Fjord 是 Apple Silicon 上的多回合推理實驗。用一台無風扇的 M5 MacBook Air（24 GB），測試跨回合快取與推測式解碼能省下多少工具任務時間。

模型是 Qwen3.5-9B 4-bit，任務是讀取多份 CSV、呼叫工具、選出最佳結果。生成迴圈、跨回合快取和推測式解碼由本專案實作，模型的前向計算使用 [MLX-LM](https://github.com/ml-explore/mlx-lm)。所有推理都在本機離線執行。

## 目前成果

**最新：** 接上 [DFlash 草稿模型](docs/dflash.zh-TW.md)後，32 題工具任務的總時間由 109 秒降到 57 秒，輸出逐 token 相同（MLX 0.33.0，每題一次，不提供計算機工具）。[做法、成績與失敗紀錄](docs/dflash.zh-TW.md)。

以下皆為實測。各列來自不同實驗，條件見[實驗方法](docs/benchmarks.md)。

**每題時間（32 題中位數）**

| 對測 | 之前 | 之後 | 輸出是否相同 |
|---|---:|---:|---|
| 加上跨回合快取 | 7.35 秒 | 5.83 秒 | 31/32 題逐 token 相同 |
| 再加上推測式解碼 | 5.00 秒 | 3.98 秒 | 32/32 題逐 token 相同 |

兩列使用 MLX 0.32.2，分開執行，基準時間因機器狀態而不同，請勿跨列相減。第一組答對 23 → 24 題，extra21 的來源檔名翻轉，不能據此推論準確率改善。第二組兩邊皆答對 24 題。

![兩組獨立實驗的每題中位耗時與逐題節省比例](docs/latency.svg)

**硬體實測**

| 項目 | 結果 |
|---|---|
| 生成速度（逐 token） | 25.8 tokens/s，約為記憶體頻寬上限的 90% |
| 讀提示速度 | 約 745 tokens/s，約為矩陣乘法峰值的 76% |
| 上下文長度 | 測到 128K，MLX 峰值 11.2 GB，未觸發記憶體保護 |
| 128K 等待時間 | 第一次 7 分 19 秒，有快取的下一回合 1.3 秒 |
| 持續運算 | 約 80 秒後降速，讀提示穩定在 66%，生成在 77%，閒置一分鐘恢復 |

**已知限制**

- `spec` 靠複製前文來猜，適合短 JSON 和重複原文的任務。一般寫作只有 0.97 到 1.17 倍，用字也可能因兩個候選幾乎同分而不同。
- 9B 常在算對百分比後選錯答案，32 題最多答對 24 題。計算與排序交給程式較可靠。
- 尚未和 `mlx_lm.server` 對測，它也有跨回合快取。

## 先試跑（免下載模型）

在專案根目錄執行 `bin/fjord run`，模擬結果應為 r03（45/50），顯示 simulated A 通過 1/1。

## 安裝

需要 Apple Silicon Mac。模擬模式和多數測試只需 Python 3.11 以上，不用安裝套件。

```sh
uv venv .venv314 --python 3.14
uv pip install --python .venv314/bin/python -r requirements.txt
```

先用 `bin/fjord doctor` 盤點快取。若缺少指定版本，再下載模型（約 6 GB，只需一次）並檢查檔案：

```sh
.venv314/bin/hf download mlx-community/Qwen3.5-9B-4bit --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53
.venv314/bin/python scripts/check_9b.py
```

## 使用

```sh
bin/fjord doctor                                      # 硬體、記憶體壓力與已快取的模型
bin/fjord run                                         # 不載入模型，用模擬後端跑一題
bin/fjord run --model 9b --engine spec --case ratio   # 用 9B 實跑一題
bin/fjord bench --model 9b --engine spec              # 五題各三次
```

有任何錯題時 `bench` 會回傳 1，這不代表程式中止。結果寫入 `results/`，每次一個新資料夾。

### 選擇引擎

| `--engine` | 內容 | 適合 |
|---|---|---|
| `mlx-lm`（預設） | MLX-LM 原本的生成流程 | 對照基準 |
| `own` | 自己的生成迴圈，每回合從頭計算 | 驗證與分段計時 |
| `cached` | 加上跨回合快取 | 一般寫作、長上下文追問 |
| `spec` | 再加上推測式解碼，複製前文來猜 | Agent 工具任務，不用下載草稿模型 |
| `flash` | 快取加上 DFlash 草稿模型，僅限 9B，[需另外下載](docs/dflash.zh-TW.md#自己試) | Agent 工具任務，目前最快 |

### 計算機工具實驗

```sh
bin/fjord bench --model 9b --suite full --calculator compare       # 有無計算機
bin/fjord bench --model 9b --suite full --calculator compare-ids   # 輸入帶不帶 ID
bin/fjord bench --model 9b --suite full --calculator compare --resume results/<中斷的資料夾>
```

完整 32 題各三輪，約 20 到 28 分鐘。續跑前會核對舊紀錄，不一致就停止。

## 效能量測

在 repo 根目錄以 `.venv314/bin/python -m scripts.<名稱>` 執行，用法寫在各檔案開頭。

| 腳本 | 回答的問題 |
|---|---|
| `bottleneck` | 時間花在哪裡，離硬體上限多遠 |
| `sustained` | 連跑十分鐘會降速多少 |
| `context_limit` | 上下文能放多長 |
| `compare_engines` | 自己的迴圈是否和 MLX-LM 逐 token 相同 |
| `compare_cache` | 多個引擎跑 32 題的速度與輸出差異 |
| `compare_flash` | DFlash 在不同內容上的速度 |
| `compare_slack` | 放寬驗證標準會快多少、錯多少 |
| `compare_prose` | 一般寫作的生成速度 |
| `simulate_lookup` | 離線估算不同猜測規則的效果 |
| `split_margin`、`prose_margin` | 輸出不同時，是捨入還是程式錯誤 |

量測前請接電源、關閉瀏覽器，並讓電腦先閒置幾分鐘。一次只跑一個模型，同時執行會讓計時失真。

## 運作方式

- **跨回合快取：** 對話模板每回合都會改寫提示結尾，而且線性注意力的狀態不能倒退。因此在改寫位置之前保存狀態快照，下一回合核對 token 相同後才接續。每題開始時清空。
- **推測式解碼：** 在 M5 上，一次算 1 到 3 個 token 的時間幾乎相同。引擎從前文找相同片段，猜接下來最多 2 個 token，再一次驗證。猜錯就用快照退回。
- **安全邊界：** 模型只能列出和讀取該題資料夾內的小型文字檔，不能執行指令。工具紀錄由執行器產生，模型無法自行宣稱成功。
- **記憶體保護：** 壓力持續警告、達到 critical，或 swap 增加超過 512 MiB 就停止。

## 專案結構

```
fjord/      核心程式：loop.py 生成引擎、flash.py DFlash、agent.py 迴圈、tools.py 工具、grading.py 評分、resume.py 續跑
scripts/    效能量測與比對腳本
tests/      單元測試
cases/      32 題測試資料（demo 題在 fixtures/）
results/    原始實驗紀錄，只存在本機，不進 git
```

測試：

```sh
.venv314/bin/python -m unittest
```

解碼邏輯的測試在 CPU 上執行，因為測試用的 float32 小模型在 M5 GPU 上，多列矩陣乘法預設以較低的 TF32 精度計算，會讓近似同分的 token 翻轉。`fjord` 匯入時預設設定 `MLX_ENABLE_TF32=0` 關閉它。這不適用於 bfloat16 的 9B。

## 繼續開發

[SPEC.md](SPEC.md) 是最初規格，[AGENTS.md](AGENTS.md) 是開發約定。

下一步優先和 `mlx_lm.server` 在相同任務與預算下對測。
