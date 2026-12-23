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
