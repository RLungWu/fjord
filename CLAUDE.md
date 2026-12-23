# Fjord 接手指引（2026-12-23 更新，台灣時間）

先讀 AGENTS.md、SPEC.md、PROGRESS.md 和 git status，用繁體中文回報。KICKOFF.md 是最初需求，已有可跑版本。等使用者要求才啟動推理。未經要求不要推送、重設工作樹、重解壓 Fjord.zip 或重做初始設定。程式與文件已併入 main 並推送到私人倉庫 RLungWu/fjord，接續工作請從 main 開始。所有結果在本機，results/ 不進 git，不能從 GitHub 取回。

## 目前狀態

最新主線見下方「主線」一節。本節是較早的 Calculator 實驗結論。

在 M5 MacBook Air 24 GB 驗證 Qwen3.5-9B 4-bit 能否主動使用 Calculator，以及正確率和時間代價。使用者重視盡量只載入一次。**兩輪配對實驗都已完成，沒有背景測試，沒有待續跑的斷點。** 統一記憶體的問題也已回答。使用者對「建立新題組並比較程式排序工具」回覆先不用，未經要求不要開始。

|實驗（32 題各三輪）|組別|答對題數|中位秒|主動呼叫題數|
|---|---|---:|---:|---:|
|compare|A 無計算機|12/32|4.538|無此工具|
|compare|calc 收 [correct,total]|19/32|7.487|28/32|
|compare-ids|calc 同上重測|19/32|7.681|28/32|
|compare-ids|calcid 收 [id,correct,total]|23/32|8.689|26/32|

- A 對 calc：8 題改善，1 題退步。其中 extra19 改善時沒有呼叫計算機，不能把提升全歸因於計算。
- calc 對 calcid：7 題改善，3 題退步，符號檢定 p 約 0.34，不足以下定論。calcid 新增配錯來源檔、把檔名當 ID 的錯誤。
- 三輪 greedy 輸出逐字相同，有效樣本是 32 題而非 96 筆，皆為同類 CSV 排名題。
- calcid 是看過這 32 題的錯誤後設計的，屬探索性結果。這組題不要再用來調整設計。
- 瓶頸是選答案，不是算術。前一輪兩組都讀齊 CSV，離線改由程式排序皆為 96/96，屬 simulated，不可當成實測。

## 結果位置

- `results/20261223-150648-581253/`：compare 前 106 筆，中斷的原始 session，勿改動。
- `results/20261223-152638-864254/`：compare 續跑的 86 筆。
- `results/20261223-merged-calculator/`：上述兩段合併的 192 筆，分析以此為準。
- `results/20261223-153830-543036/`：compare-ids 完整 192 筆。
- results/ 內 20261223-1526xx 至 1538xx 之間的其他資料夾多為模擬驗證，以 config.json 的 status 分辨 simulated 與 measured。

## 執行與驗證

1. 使用現有 .venv314、bin/fjord 和本機 HF 快取。實測前先執行 `.venv314/bin/python -m unittest`（上次 39 項通過）、`bin/fjord doctor`、`.venv314/bin/python scripts/check_9b.py`。9B revision 8b2b98c00a6b4d291155e4890773ca8f769aee53 已核准並下載，無需 --four-bit。35B 未獲下載授權。勿啟用遠端模型程式碼、勿改系統記憶體限制。
2. 實測命令為 `bin/fjord bench --model 9b --suite full --calculator compare` 或 `compare-ids`，每輪 192 筆，實測分別約 20 與 28 分鐘。不要同時跑兩個模型，會影響記憶體與計時。
3. 中斷後加 `--resume SESSION [SESSION ...]` 續跑，資料夾依時間順序列出。程式會核對設定、題序、評分和計算機輸出，不一致即停。含 watch_stop 的紀錄會被拒絕，需人工處理，不要直接改原始檔。
4. 合併用 `.venv314/bin/python -m fjord.resume TARGET.jsonl SESSION ...`，只寫新檔。分析用 `-m fjord.paired <JSONL>` 和 `-m fjord.diagnose <JSONL>`。CLI 有錯題會回傳 1，需檢查筆數與 halt 原因分辨中止。
5. 固定條件為 6 次工具、1024 生成 tokens、180 秒、greedy、thinking off、每題三次。不要跳過壓力或 swap 保護。保留 A、calc、calcid 作為可切回的基準。
6. 相關檔案有 fjord/tools.py（計算工具，無 eval）、agent.py（提示和執行器）、grading.py（精確分數評分）、resume.py（續跑與合併）、paired.py（配對分析）、diagnose.py（離線重算）、scripts/build_cases.py（已產生資料，勿覆寫）。Mock 不會主動用 Calculator，另有腳本測試。

## 主線：從底層往上自建，並找出 M5 Air 極限

使用者已確認這是真正目標，工具格式實驗屬支線。原先提議的新題組仍是先不用。

1. 已完成：自己的生成迴圈 fjord/loop.py，用 `--engine own` 開啟。111 組與 MLX-LM 逐 token 相同，比對工具為 scripts/compare_engines.py。
2. 已完成：跨回合快取，用 `--engine cached` 開啟。每題中位時間 7.35 → 5.83 秒。31/32 題與無快取版逐 token 相同，extra21 因提示切段的數值差異而不同，已確認不是快照錯誤。成績須與其他引擎分開記錄，勿把 24/32 對 23/32 當成提升。比對工具為 scripts/compare_cache.py 與 split_margin.py。
3. 已完成：上下文量測 scripts/context_limit.py，2K 至 128K 全部跑完且答對，未觸發保護，峰值 11.18 GB。128K 冷啟動 439 秒，快取後下一回合 1.3 秒。16K 同長度越跑越慢，長度與持續負載尚未分離，32K 以上只有一次。量測前請使用者先關閉瀏覽器。
4. 已完成：持續負載 scripts/sustained.py。冷機 8K 提示約 745 tokens/s、生成 25 tokens/s，約 80 秒後降速，十分鐘穩定在 492 與 19.7，閒置一分鐘完全恢復。熱機時 8K 至 32K 提示速度幾乎不變。比較速度時要交錯，或先閒置降溫。
5. 已完成：瓶頸分析 scripts/bottleneck.py。生成達實測頻寬上限約 90%，讀提示達矩陣乘法峰值約 76%。一次算 1 至 3 個 token 幾乎同價，離線模擬每次猜 1 個 token 可讓 JSON 任務的生成約 1.49 倍速（simulated）。
6. 已完成：推測式解碼，用 `--engine spec` 開啟，含快取。32 題與 cached 逐 token 相同，每題中位 5.00 → 3.98 秒，生成約 1.29 倍。一般寫作約 0.97 至 1.17 倍，且會因近似同分而用字不同。邏輯測試請在 CPU 上跑。單列與多列的精度差有兩個原因：float32 是 M5 預設走 TF32，多列較不準，可設 `MLX_ENABLE_TF32=0`；9B 的 bfloat16 4-bit 則相反，MLX 0.32.2 單列較不準，0.32.4 起已修正。建議升級 0.33.0，但尚未執行，9B 也未實測，見 PROGRESS.md「精度差異的原因」。
   目前主線是推理效能。下一步：查 4 至 16 tokens 寬度的成本跳升，或以受限解碼填入固定 JSON。論文摘要使用者決定改用雲端，不在 Fjord 做。
7. 使用者對下載 35B 3-bit（16.1 GB）回覆先不用，未經要求不要下載。

## 先前實驗與硬體問題

原五題 2B/9B 均 9/15，9B 讀齊全部 CSV，2B 漏讀三次。9B thinking compare 在 results/20261223-144851-705650，off 9/15、on 0/15，開啟時列檔前已用完 1024 tokens。不能泛化到其他採樣或預算。詳見 PROGRESS.md。

使用者對統一記憶體的直覺部分正確。Apple Silicon 上 MLX 陣列可由 CPU/GPU 共用，對大型共享資料及避免超出獨顯容量後頻繁搬移特別有利。獨顯若權重與 KV 常駐 VRAM，每次工具呼叫通常只交換少量資料，無需搬整個模型。Fjord 目前每回合重新編碼並生成，沒有跨回合 KV 重用。這輪只量了工具與端到端時間，沒有直接量 PCIe 流量或跨硬體對照，不能宣稱 UMA 更快。可引用 [Apple](https://developer.apple.com/videos/play/wwdc2020/10686/)、[MLX](https://github.com/ml-explore/mlx)、[CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device)。
