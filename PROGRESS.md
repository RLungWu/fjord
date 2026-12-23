初始狀態：已提供規格與單題評分器，尚無 Mac 實測。
初始驗證 python3 scripts/score.py fixtures/runs.csv examples/{pass,fail}.json 分別執行得到 PASS (0)、FAIL (1)。下一步測試工具邊界。
python3 -m unittest 通過工具邊界測試，拒絕越界、連結、二進位與超長檔。下一步模擬。
python3 -m unittest 三組通過，含模擬三題與 JSON、證據、預算、逾時、越界。下一步跑完整 bench。
python3 -m fjord bench 模擬 15/15，原始例外與新 trace 分開評分。M5 2B pilot 496 tokens 回 OK，demo 答 r01 失敗，下一步 A/B 比較逐列百分比提示。
原始配置兩次 A 暖機 warning → warning，swap 增量 0 MiB，依規格停止。下一步改用本地 4-bit，分開記錄。

## 2026-12-23 M5 24 GB

- 使用者同意後由 Claude Code Opus 5.6 唯讀審查 tools.py、score.py。已補強事件內容、整數型別、錯誤輸入與非物件動作。python3 -m unittest 共 6 項通過。附帶範例仍為 0、1。
- 本機 Qwen3.5-2B，revision 見 README，使用 MLX-LM 0.31.3。原始配置兩次持續 warning 的暖機存在 results/20261223-133533-191079、20261223-133604-887088，沒有當成正式成績。
- bin/fjord bench --model --four-bit --variant AB，results/20261223-133640-054817。載入含轉換 1.046 秒，MLX 任務峰值最大 1,579,481,050 bytes。每題前後 pressure normal，swap 增量皆 0 MiB。A 9/15，中位 0.907 秒，B 6/15，中位 0.919 秒。兩版各呼叫工具 30 次。A 在 demo 答錯三次，multi 三次漏讀，B 另在 ratio 答錯三次。保留 A。單檔三題 A 6/9，未達 9/9。
- bin/fjord bench --model --four-bit --context 512 初版問「代碼」得到 Python 文字，失敗保留於 results/20261223-133720-825989，未執行模型輸出。改問「通關密語」後固定相同查詢，512、2048、4096、8192、16384 實際輸入 tokens 各一次成功，首 token 約 0.279、0.835、1.433、2.679、5.541 秒。只適用單次檢索。
- 下一步先測明確列出尚未讀取檔案的工具回饋，再評估更大模型。尚無合格配置，未做十分鐘持續負載、最大容量或日用排名。MLX-VLM 未實測。
9B 前置驗證：python3 -m unittest 7 項通過，bin/fjord bench 模擬 15/15。新增載入前後 swap 差與壓力停止檢查，等待已核准權重完成。
Claude Code 三份審查後統一 MLX 快取上限 64 MiB，新增每 0.5 秒取樣的壓力監測，首次停止條件保留到下一個 token 或操作邊界。python3 -m unittest 10 項通過，bin/fjord bench 模擬 15/15。下一步同條件重測。

9B 已核准並快取 8b2b98c00a6b4d291155e4890773ca8f769aee53。python3 scripts/check_9b.py 兩分片和 tokenizer 的 SHA-256 通過。2B 重測 results/20261223-135349-198090 在第一題前後 warning 停止。bin/fjord bench --model 9b --context 512 首次結果 unavailable，results/20261223-143016-255249 載入前已 warning，swap 5392.69 MiB。接續入口 bin/check-9b。35B 只查詢倉庫資訊，未下載。

## 9B 續測（2026-12-23）

.venv314/bin/python -m unittest 10 項通過。bin/check-9b 三份 SHA-256 通過，初始壓力 normal、swap 0 MiB。512-token 查詢答對，首 token 1.549 秒，結果 results/20261223-144343-096529。基準 results/20261223-144347-529486 跑完 A 版 15 題，9/15，中位 3.326 秒，36 次工具，六次 wrong_answer，因有錯題退出 1。三份單檔合計 6/9，未達合格線。下一步逐級測試 2K 至 16K，交錯 A/B 驗證原先百分比提示。

重播 15 筆 grade 均與原評分一致。正式題峰值 MLX 5,658,055,344 bytes、程序 RSS 4,818,436,096 bytes，取樣 swap 增量最高 0 MiB。bin/fjord bench --model 9b --context 2048 在載入時持續 warning（results/20261223-144456-201812），未執行查詢，停止升級。系統恢復 normal 後 bin/fjord bench --model 9b --variant AB 同樣在載入時停止（results/20261223-144522-720660）。2K 以上與 B 成績 unavailable，沒有進行十分鐘負載。下一步在記憶體餘裕較大時驗證單次載入連續測試，優先重驗 2K，不升級 35B。

## 9B thinking 對照

.venv314/bin/python -m unittest 通過 11 項，加入診斷後 python3 -m unittest 通過 12 項。bin/fjord bench --variant AB 模擬兩組都 15/15。python3 -m fjord.diagnose 重播 133640 與 144347 的 runs.jsonl，A 組均 9/15。2B 讀齊 12/15，9B 讀齊 15/15。demo 差距各 10、0 百分點，multi 各 5、3 百分點。新增 bin/fjord bench --model 9b --thinking compare，單次載入，交錯順序，固定 A 提示與每題 1024 生成 tokens。檢查本機 tokenizer 可解碼結束標記 248069。下一步檢視首次可見輸出、工具覆蓋與截斷。

離線診斷新增 simulated_ranking_passes。重播先前 A 基準時，若用程式對已讀資料做決定性排序，2B 12/15，9B 15/15。此為 simulated，不納入 measured 成績。測試初版漏填 case，補上後 .venv314/bin/python -m unittest 13 項通過。下一步等本輪完整紀錄再重播。

bin/fjord bench --model 9b --thinking compare 完整執行 results/20261223-144851-705650。一次載入，暖機各一次，正式 30 筆。off 9/15，中位 3.955 秒，36 次工具，6 次選錯。on 0/15，中位 49.560 秒，全部在列檔前 1024 tokens 截斷。退出碼 1 來自錯題。python -m fjord.diagnose 重播確認。這只回答固定 greedy 與短預算下的差異，無法判斷 thinking 讀檔後的排序能力。下一步保留基準，測試僅在讀齊 CSV 後開啟 thinking，並獨立對照程式排序。

## 9B 自主 Calculator

新增 27 題至 32 題，原始五題保留為 core。執行前固定主要指標為全部配對題的最終正確率。A 對照 calc（多一段可選計算機說明與工具），greedy、不開 thinking、單題 6 次工具、1024 生成 tokens、180 秒。工具只算模型提交的數字，回傳原順序百分比，不代選。每題三輪，分列採用率、錯誤、工具耗時與中位端到端延遲。python3 scripts/build_cases.py 建立資料，.venv314/bin/python -m unittest 15 項通過，bin/fjord bench --suite full --calculator compare 模擬各 96/96，Mock 沒有自行選用計算機，呼叫路徑獨立測試。下一步實測。
新增 python3 -m fjord.paired 配對報告。初版測試以空物件模擬選錯，實際應歸類 schema，改用有效格式錯誤 ID 後 16 項通過。支援重播核對百分比、輸入數對、採用率及工具時間。

2026-12-23 15:18 使用者要求暫停轉往 Claude。已 SIGINT 停止（130），無背景推理。results/20261223-150648-581253/paired.md 已重播，53/96 組完整配對，A 20/53、calc 32/53，47 次主動呼叫全執行成功。已核對前 106 筆正式題序，下筆第二輪 extra17 calc。剩餘 86 筆，CLI 尚無 resume。等待使用者要求繼續，細節見 CLAUDE.md。


## 9B 自主 Calculator 完成（2026-12-23 續跑）

新增 fjord/resume.py 與 bench 的 --resume SESSION [SESSION ...]。續跑前核對設定、套件版本、暖機、題序、每筆 grade 與計算機輸出，載入後核對模板與量化，不一致即停。python -m fjord.resume TARGET SESSION... 合併成新檔，每筆保留 origin（來源 session 與行號），拒絕不完整或覆寫。含 watch_stop 的紀錄會被拒絕，需人工處理。.venv314/bin/python -m unittest 20 項通過，模擬在 106 筆切斷後續跑合併，與未中斷結果一致。

bin/fjord bench --model 9b --suite full --calculator compare --resume results/20261223-150648-581253 完成剩餘 86 筆，結果 results/20261223-152638-864254，退出 1 來自錯題，非中止。合併檔 results/20261223-merged-calculator/runs.jsonl，192 筆、96 組、題序正確，無落單，paired 與 diagnose 重播通過。舊資料夾 SHA-256 未變。

|完整配對|A|calc|
|---|---:|---:|
|答對|36/96|57/96|
|不同題目|12/32|19/32|
|中位秒|4.538|7.487|
|wrong_answer / schema|48 / 12|33 / 6|

- 三輪輸出逐字相同，有效樣本是 32 題而非 96。8 題改善、1 題退步（ratio），11 題都對、12 題都錯。
- 28/32 題主動呼叫，每題一次，全部執行成功。8 題改善中 extra19 沒有呼叫，屬提示差異。
- 27 題提交的數對與已讀 done 列完全一致，仍有 12 題答錯：7 題選了較低百分比，3 題百分比同分選錯 ID，2 題有完成項卻輸出 null。另一題 extra27 輸入不完全一致也答錯。
- 計算工具中位 0.061 ms。輸入 tokens 各回合合計中位 664 → 1391，生成 50 → 78，增加的時間來自模型而非計算。
- 兩段 session 載入 2.001、1.553 秒，MLX 峰值皆 5,938,860,066 bytes，RSS 峰值 3,713,990,656、3,751,723,008 bytes，swap 增量 0，壓力全程 normal。
- 兩組都讀齊全部 CSV，由程式決定性排序的 simulated 結果皆 96/96，不列入 measured。

下一步實驗：保留此基準，計算機改為回傳帶 ID 或已排序的結果，檢查能否減少選錯。

## 帶 ID 的 Calculator（執行前登記）

新增 --calculator compare-ids，基準 calc 對照 calcid，單次載入、順序交錯、32 題各三輪。calcid 收 [id,correct,total]，依輸入順序回傳 [id,百分比]，不排序、不代選，提示只改格式說明。模型、greedy、thinking off、6 次工具、1024 tokens、180 秒不變。主要指標為 32 個不同題目的答對數與配對增減，次要指標為 ratio 是否恢復、數字正確卻選錯的題數、採用率、端到端中位秒。這 32 題的錯誤已被檢視過並據此設計本改動，因此結果屬探索性，不是獨立驗證。

### 結果

bin/fjord bench --model 9b --suite full --calculator compare-ids 完整執行 results/20261223-153830-543036，單次載入 1.442 秒，192 筆正式紀錄，退出 1 來自錯題。題序、grade、計算機輸出重播通過，.venv314/bin/python -m unittest 24 項通過。

|完整配對|calc|calcid|
|---|---:|---:|
|不同題目答對|19/32|23/32|
|三輪合計|57/96|69/96|
|中位秒|7.681|8.689|
|主動呼叫題數|28/32|26/32|
|wrong_answer / schema|33 / 6|24 / 3|

- 7 題改善（ratio、extra07、10、14、17、24、26），3 題退步（extra12、16、23）。雙尾符號檢定 p 約 0.34，不足以排除巧合。
- 三輪逐字相同，calc 與前一輪實驗的輸出也逐字相同，有效樣本為 32 題。
- calcid 剩餘 9 題：同分選錯 ID 2（demo、extra12），選較低百分比 2（multi、extra08），來源檔配錯 2（extra16、extra21），把檔名當 ID 1（extra23），漏送最佳列後選錯 1（extra27），有答案卻輸出 null 1（extra09）。
- 輸入 tokens 合計中位 1391 → 1521，生成 78 → 90.5。MLX 峰值 5,986,882,396 bytes，RSS 峰值 4,550,705,152 bytes，swap 增量 0，壓力全程 normal。

下一步實驗：先建立未檢視過的新題組，再比較 calcid 與由執行器依已讀 CSV 決定性排序的工具。現有 32 題不再用來調整設計。

## 自己的生成迴圈，第 1 步（2026-12-23）

使用者確認方向是從底層往上自建 Agent，並找出 M5 Air 的極限。新增 fjord/loop.py 與 --engine own（預設仍為 mlx-lm），自行處理提示分段、greedy 選 token、停止、預算、解碼與分段計時。模型前向計算、各層狀態容器與 tokenizer 仍借用 MLX-LM。提示 [1,T] 先算前 T-1 個，再單獨算最後一個，每段 2048，與 MLX-LM 相同以避免捨入差異。尚無跨回合重用。

.venv314/bin/python -m unittest 28 項通過（系統 python3 無 mlx 時略過 4 項）。python -m scripts.compare_engines results/20261223-153830-543036 calcid 單次載入，兩引擎交錯，結果 results/20261223-161737-967190-engines：

- 107 個不重複提示加 3 個預算截斷、1 個 2238 tokens 雙段提示，共 111 組。token ID、文字、停止原因全部相同，107 組也與舊紀錄相同。
- 首 token 中位 1.059 → 0.927 秒，生成 25.0 → 25.5 tokens/s，逐組估計耗時比中位 0.932（範圍 0.61 至 1.27）。波動大且未查明原因，不宣稱加速。
- 新迴圈時間組成：提示處理 47.1%，最後一個提示 token 3.6%，生成 49.2%，編碼 0.1%。
- 2238 tokens 提示答對，首 token 4.682 秒，MLX 峰值 6,583,872,052 bytes。swap 增量 0，結束時壓力 normal。僅單次，不算完成 2K 分級測試。
- bin/fjord run --model 9b --engine own --calculator ids --case ratio 完整執行，輸出與舊紀錄相同（results/20261223-162541-286858）。

快取前提檢查（僅 tokenizer）：75 個接續回合中，沒有一個能直接從前一回合的結尾續接。模板在生成提示尾端加入空的 think 區塊，進入歷史後會移除，每次都在提示結尾前 4 tokens 處分岔。線性注意力狀態不能倒退，因此第 2 步應在分岔點前保存狀態快照，下回合從快照重算該次回答與新增內容，這樣提示 tokens 不變。

## 跨回合快取，第 2 步（2026-12-23）

新增 --engine cached。每回合在歷史渲染結尾（提示結尾前 7 tokens）保存狀態，下回合核對 token 前綴後接續。注意力層記長度並截回，線性層保留舊陣列參照，不複製。agent.run 每題開始時 reset，中斷的回合不留狀態，前綴不符則從頭計算。.venv314/bin/python -m unittest 33 項通過，含同架構隨機小模型的多回合、倒退、改寫歷史、中斷與隔離測試。

python -m scripts.compare_cache calcid，32 題各一次，單次載入，own 與 cached 交錯，結果 results/20261223-162838-997968-cache：

|指標|own|cached|
|---|---:|---:|
|每題中位秒|7.350|5.828|
|總秒數|264.2|207.7|
|等待首 token 總秒數|144.0|81.6|
|MLX 峰值 bytes|6,125,028,188|5,612,439,534|
|答對|23/32|24/32|

- 逐題耗時比中位 0.800（0.682 至 0.864），32 題全部變快。53,837 個輸入 tokens 重用 34,878 個（64.8%）。
- 第一回合較慢（中位 0.848 → 0.964 秒），第二回合起首 token 中位約 0.41 至 0.96 秒，無快取為 0.76 至 2.04 秒。
- **未達原訂「全部逐 token 相同」標準**：31/32 題相同，extra21 最後一回合的來源檔由 north-21 變成 east-21，碰巧答對。不能算成正確率提升。
- 原因檢查 scripts/split_margin.py，results/20261223-163755-102959-margin.json：完全不重用狀態，9 種切段中有 4 種選 east，兩候選分數差由 +1.50 到 -0.875。相同切段從頭計算與快照重放的分數完全相同（27.375、28.000）。判定為 bfloat16 運算下切段造成的數值差異，不是快照錯誤。此檢查只涵蓋這一處分岔。
- 因此 cached 視為另一組設定，與 own、mlx-lm 的成績分開記錄。同一設定內比較才有效。
- 一次 CLI 測試在載入時因 sustained warning 停止（results/20261223-163652-583345），未執行推理。恢復 normal 後重跑通過。

## 上下文極限，第 3 步（2026-12-23）

.venv314/bin/python -m unittest 34 項通過。python -m scripts.context_limit 用 cached 引擎單次載入，2K 至 16K 各三次，32K 至 128K 各一次，結果 results/20261223-164156-764525-context。使用者先關閉 Chrome 與 Edge，開始時可用記憶體 77%。合成系統紀錄在 5% 與 50% 處各藏一組密語，冷啟動問前者，下一回合用快取問後者。生成速度取固定 64 tokens。答錯只記錄不停止，記憶體保護會停止。

|目標|冷啟動首 token 秒|提示 tokens/s|生成 tokens/s|快取後首 token 秒|KV GB|MLX 峰值 GB|兩問答對|
|---:|---:|---:|---:|---:|---:|---:|---:|
|2K|2.78|733|26.7|0.280|0.08|6.58|6/6|
|4K|5.52|740|26.4|0.291|0.14|6.65|6/6|
|8K|11.64|703|25.8|0.307|0.28|6.77|6/6|
|16K|31.98|512|18.5|0.539|0.55|7.05|6/6|
|32K|76.29|429|16.4|0.656|1.08|7.58|2/2|
|64K|173.52|378|11.8|1.141|2.16|8.77|2/2|
|128K|439.24|298|8.2|1.334|4.30|11.18|2/2|

- 跑完預設上限 128K，未觸發保護。swap 增量 0，每級結束時壓力 normal。因此 128K 是已測過的長度，不是硬體上限。模型標示上限 262,144，未測。
- KV 每 token 約 32 KB，與設定推算相符。MLX 建議工作集為 19,069,665,280 bytes。
- **長度與持續負載混在一起**：16K 三次冷啟動依序為 27.60、31.98、35.98 秒，同長度越跑越慢，長度由短到長也沒有隨機化。16K 以上的減速不能全歸因於長度。系統未回報溫度警告，原因未確認。
- 32K 以上各只有一次。密語檢索很簡單，不代表模型在長文上的推理能力。
- SPEC 的 180 秒任務時限下，冷啟動約到 64K（173.5 秒）就幾乎用盡。

下一步實驗：固定長度連跑十分鐘以上，比較首尾速度，分離持續負載與長度的影響。冷卻後以相反順序重測 16K 以上。

## 持續負載，第 4 步（2026-12-23）

python -m scripts.sustained，own 引擎單次載入，結果 results/20261223-165921-925147-sustained。固定 8K 提示從頭計算加 128 tokens 生成，連跑 27 次、最後一次於 583 秒開始，再不停頓測其他長度，最後閒置 60 與 120 秒重測。接電源、瀏覽器關閉。

|階段（8K）|提示 tokens/s|生成 tokens/s|首 token 秒|macOS 熱狀態|
|---|---:|---:|---:|---|
|開始兩次|748、740|25.5、25.2|11.0、11.1|nominal|
|最慢區間（約 2 至 5 分鐘）|434 至 474|17.6 至 19.1|17.4 至 18.9|fair|
|最後兩分鐘中位|492|19.7|16.7|fair|
|閒置 60 秒後|740|25.8|11.1|nominal|
|再閒置 120 秒後|747|26.1|11.0|nominal|

- 約 80 秒後開始明顯變慢，2 至 5 分鐘最低，之後回升並穩定。穩定值相對開始時，提示處理約低 34%，生成約低 23%。
- 閒置一分鐘即完全恢復，熱狀態同步在 fair 與 nominal 間切換，符合散熱限速。沒有量頻率或功耗，仍屬間接證據。
- 熱機時 8K、16K、32K 的提示處理為 452、455 至 465、453 tokens/s，幾乎相同。前一輪在 16K 與 32K 看到的減速主要來自持續負載，不是長度。生成在 32K 為 16.8，較 8K 的 18.3 略慢。
- 熱機 2K 兩次為 370 與 475 tokens/s，樣本少且波動大。64K 以上未在熱機狀態重測，長度影響仍未分離。
- swap 增量 0，壓力全程 normal，未觸發保護。
- 影響：先前連續執行的 32 題實驗多半處於熱機狀態，絕對秒數偏慢。交錯配對的比較仍有效。

## 硬體極限，瓶頸分析（2026-12-23）

使用者決定以推理效能為主線，論文摘要改用雲端，不在 Fjord 做。python -m scripts.bottleneck 單次載入，每組先休息以避開熱降速，結果 results/20261223-190941-008493-bottleneck.json。壓力 normal，swap 增量 0。

- 實測讀取頻寬 128.6 GB/s（Apple 公布規格 153 GB/s）。bfloat16 矩陣乘法峰值 13.5 TFLOPS。
- **生成**：每 token 需讀約 4.47 GB 權重（語言模型 5.04 GB 扣除 embedding 0.57 GB），以實測頻寬推算下限 34.7 ms、上限 28.8 tokens/s。實測單步 38.7 ms、25.8 tokens/s，已達約 90%。MLP 占 22.0 ms，線性注意力 9.2，lm_head 4.5，一般注意力 2.4。Python 建圖約 2.4 ms，非同步送出時可與 GPU 重疊。
- **讀提示**（2048 tokens）：MLP 1,696 ms，線性注意力 848，一般注意力 207，合計約 2.75 秒、745 tokens/s，與先前端到端相符。由權重大小估算約 28 TFLOP，在矩陣乘法峰值下需約 2.1 秒，已達約 76%。線性注意力只達約 58%，MLP 約 86%。
- 同表 whole_step 的 3,112 ms 包含對全部位置計算 lm_head，實際引擎不會這樣做，勿拿來當提示速度。
- **一次多 token 的成本**（1K 上下文，ms）：1→41.8、2→40.9、3→41.6、4→47.3、6→70.8、8→81.9、12→121.3、16→114.5、24→129.2、32→121.7。1 至 3 個幾乎同價，5 個以上突然變貴但 16 至 32 又持平，中間寬度可能有核心選擇或效率問題，原因未查。
- **simulated**：python -m scripts.simulate_lookup 用 138 回合舊輸出離線估算。從前文複製後續 token 當猜測，每次猜 1 個，接受率 56%，生成約 1.49 倍速。猜 2 個 1.26 倍，猜 5 個以上反而變慢。這些輸出是短 JSON 且大量複製原文，屬有利情境，一般文章會較低。

下一步實驗：實作每次猜 1 個 token 的推測式生成，以狀態快照處理猜錯，與逐 token 版比對輸出和時間。其次查 4 至 16 tokens 寬度變貴的原因。

## 推測式解碼（2026-12-23）

新增 --engine spec，建立在 cached 之上。從提示與已生成內容找最近一次相同的 1 至 3 個 token，複製其後續當猜測，與待算 token 同一次前向計算驗證。每次最多猜 2 個，總寬度上限 3（離線模擬最佳規則，simulated 1.54 倍）。猜錯時以狀態快照還原，已確定的 token 併入下一次計算。不需另一個模型。

- 初版在猜中後重送已涵蓋的 token，單元測試抓到後修正。.venv314/bin/python -m unittest 39 項通過，解碼邏輯測試固定在 CPU。
- 精度檢查：隨機小模型 60 組，CPU 與逐 token 版全同，GPU 有 5 組不同，分數差皆小於 0.0031。M5 GPU 的 float32 多列矩陣乘法相對 CPU 最大誤差 0.20，單列為 0.0004（數值規模約 266）。此結論只適用 float32，9B 的情況相反，extra21 的翻轉不能用它解釋，見文末「精度差異的原因」。
- python -m scripts.compare_cache calcid cached spec，結果 results/20261223-191358-573030-cache，單次載入、交錯：

|32 題各一次|cached|spec|
|---|---:|---:|
|每題中位秒|5.002|3.983|
|總秒數|174.6|142.5|
|生成 tokens/s|24.4|31.4|
|答對|24/32|24/32|

- 32/32 題逐 token 相同，32 題全部變快，逐題耗時比中位 0.808（0.703 至 0.896）。生成約 1.29 倍，低於模擬的 1.54 倍。猜 2,178 個中 1,001 個（46%），每次計算平均 1.53 個 token。差距可能來自無法提前送出下一步，未單獨量測。
- cached 組與先前的 cached 執行 32/32 相同。
- **一般寫作幾乎沒有幫助**：python -m scripts.compare_prose cached spec，results/20261223-192114-596498-prose.json。解釋 0.97 倍、故事 0.98 倍、程式碼 1.01 倍、改寫 1.17 倍，各一次，160 tokens 內。
- 四篇寫作都在第 35 至 63 個 token 出現不同用字。scripts/prose_margin.py 不用推測、以寬度 1 至 3 重算，兩候選分數差為 0 至 0.25，其中兩處完全同分，判定為近似同分翻轉。因此 spec 在自由寫作中不保證與逐 token 版相同，品質差異未評估。

下一步實驗：查 4 至 16 tokens 寬度成本跳升的原因，若能壓平就可一次猜更多。或讓執行器直接填入固定的 JSON 字串，提高猜中率。

## 精度差異的原因（2026-12-23）

更正先前「M5 GPU 多列精度較低」的說法。這是兩個不同原因，上游都已知，不需開新 issue。以下只用合成矩陣和隨機小模型，沒有載入 9B。0.33.0 裝在暫存環境，.venv314 仍是 0.32.2。

- **float32**：M5 神經加速器對多列矩陣乘法預設用 TF32 精度，MLX 視為預期行為（ml-explore/mlx#3534、#3860）。MLX_ENABLE_TF32=0 可關閉，須在程序啟動時設定，對 bfloat16 無效。
- **bfloat16 4-bit（9B 的格式）**：0.32.2 單列計算偏移項時，四個輸入先以 bfloat16 相加才轉 float32，單列反而較不準。離線模擬此捨入與 GPU 單列輸出 100% 逐位相同。改走上一代 GPU 路徑誤差不變，並非 M5 獨有。ml-explore/mlx#4516 已修正，0.32.4 起包含。
- 4-bit 對 float64 參考值的相對誤差：

|格式|0.32.2 單列|0.32.2 兩列|0.33.0 單列|
|---|---:|---:|---:|
|bfloat16|7.3 至 7.8e-3|1.7e-3|1.7e-3|
|float16|8.6 至 8.9e-4|2.1e-4|2.1e-4|

- 隨機小模型各 300 組，逐 token 與 spec 的不一致次數：

|小模型|0.32.2|0.33.0|
|---|---:|---:|
|bfloat16 4-bit|200|1|
|bfloat16 未量化|5|0|
|float32|23|1|
|float32，MLX_ENABLE_TF32=0|0|0|

- 單元測試在 0.32.2 為 39/39。0.33.0 預設為 38/39，test_turns_match_uncached 失敗。擴大成 72 回合，GPU 預設 0.32.2 有 2 回合、0.33.0 有 7 回合分歧，前兩名分數差皆小於 GPU 誤差；關閉 TF32 後兩版皆為 0，0.33.0 在 CPU 上也是 0，故非快取邏輯錯誤。0.33.0 關閉 TF32 後 39/39。
- 0.33.0 一次算 16 列時，bfloat16 4-bit 誤差由 1.6e-3 升到 2.1e-3，原因未查。
- 0.32.2 的 CPU 量化矩陣乘法在 bfloat16 誤差達 2.5e-2 至 7.3e-2，不可當參考值，0.33.0 已正常。
- 9B 的 extra21 翻轉與寫作用字不同是否由單列誤差造成，仍是推論，未實測。
- 升級會改變單列結果，新舊版成績須分開記錄。

下一步實驗：升級到 0.33.0 並固定 MLX_ENABLE_TF32=0 跑測試，再重量 1 至 16 tokens 寬度的成本。新版加入 3 至 16 列的專用核心（ml-explore/mlx#4787），跳升可能已改變，未驗證。

## v0.1 公開前整理（2026-12-24）

- 英文 README、繁中 README.zh-TW.md、推理流程圖、docs/benchmarks.md 與兩張 SVG。未修改引擎或推送。
- measured（沿用 12/23 實測）：以 Python statistics.median 重算上列兩份 pairs.jsonl，各 32 題，中位秒數 7.350 → 5.828、5.002 → 3.983，逐 token 一致 31、32 題。context 圖依上表取值。
- simulated：git archive HEAD 加入新版文件，在暫存副本 python3 -m venv --without-pip env，啟用後 python3 -m unittest 共 39 項，25 通過、14 需 MLX 略過。bin/fjord run 1/1（r03），工作目錄 bin/fjord bench 15/15。相對檔案連結、SVG XML、git diff --check 通過。
- unavailable：bin/fjord doctor 可見本機模型，晶片與 RAM 為 null。.venv314/bin/python -m unittest 在載入 MLX 時中止，單獨 import mlx.core 回報 No Metal device available。本次實機新成績 null，未下載權重。
- git log --all -p 與 git rev-list --objects --all 初篩未見常見金鑰、權重或原始紀錄。提交者資料含個人信箱，公開前需決定是否保留。未改寫歷史。
- 下一步在可用 Metal 的 Mac 重跑完整測試，再固定模型、提示與預算對測 mlx_lm.server。
