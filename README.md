# Fjord

在 Apple Silicon 上以本機模型執行唯讀 CSV 任務，記錄每次工具呼叫、答案、延遲和記憶體使用量。第一版實驗見 [PROGRESS.md](PROGRESS.md)，原始規格見 [SPEC.md](SPEC.md)。

## 啟動

在 repo 根目錄執行。模擬模式使用 Python 3.11 以上的標準庫。

```sh
bin/fjord doctor
bin/fjord run
bin/fjord bench --variant AB
python3 -m unittest
```

實測採用 Python 3.14 和 MLX-LM 純文字後端。這台 Mac 已備妥 .venv314。新環境可執行以下安裝命令，安裝套件需要網路。

```sh
uv venv .venv314 --python 3.14
uv pip install --python .venv314/bin/python -r requirements.txt
```

```sh
bin/fjord run --model --four-bit --case tie
bin/fjord bench --model --four-bit --variant AB
bin/fjord bench --model --four-bit --context 512
```

- 單獨指定 `--model` 選用本機 Qwen3.5-2B 快取 revision 15852e8c16360a2fea060d615a32b45270f8a8fc。也可傳入受信任的本機相容模型絕對路徑。權重缺失時不下載。doctor 的快取清單不保證相容。
- `--four-bit` 將原始權重以 affine、group size 64 在記憶體量化，原檔不變。省略時直接載入原始權重，本機曾連續出現壓力警告。
- run 可指定 demo、tie、ratio、multi、empty。bench 每種提示暖機一次，再交錯跑五題各三次。任何正式題失敗會回傳 1。A 是基準，B 加入逐列計算提示。每次呼叫使用新上下文，沒有跨任務快取。
- context 是獨立的單次查詢。依序測 512、2048、4096、8192、16384，只有前次 halt 為 false 才往上。查詢在末尾，目標在開頭。量測涵蓋前後記憶體取樣，無法排除瞬間尖峰。180 秒上限以 Python SIGALRM 控制，原生運算可能延後中斷。
- 每次執行在 results 下建立新目錄。config.json 記錄環境與模板，runs.jsonl 保留暖機和失敗，report.md 排除暖機，probe.json 記錄長度測試。時間以秒、記憶體以 bytes、swap 以 MiB 計。模擬只測流程，以 UTF-8 bytes 代理生成預算。缺失的量測為 null。
- 只掛載該題固定資料夾的第一層，最多 64 項，單檔 4096 bytes，JSON 工具負載上限 8192 bytes。執行紀錄含明文，僅供本機使用。沒有 OS 層隔離。

## 重播單題評分

```sh
python3 scripts/score.py fixtures/runs.csv examples/pass.json
python3 scripts/score.py fixtures/runs.csv examples/fail.json
```

舊範例只驗證事件名稱與順序、檔名及答案，預期 PASS (0) 與 FAIL (1)。新紀錄另驗檔案內容。可從 runs.jsonl 取一行 demo 紀錄另存 JSON，替換上面的範例路徑。完整五題使用 fjord/grading.py 評分。

## Qwen3.5-9B 4-bit

本機快取採用 [mlx-community/Qwen3.5-9B-4bit](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53)。下載完成後執行以下命令。已量化，請省略 --four-bit。

```sh
python3 scripts/check_9b.py
bin/fjord bench --model 9b --context 512
bin/fjord run --model 9b
bin/fjord bench --model 9b
```

若出現記憶體停止訊息，先檢查 results 下的 config.json 和最後一筆紀錄。載入前需能讀取 swap 且壓力正常。載入後若壓力持續 warning、出現 critical 或 swap 增加超過 512 MiB 會停止。載入階段與推理分開記錄。
一鍵續測可執行 `bin/check-9b`。它會先驗檔、跑 512-token 檢索，通過後進入 A 版五題各三輪。若記憶體壓力未恢復正常，請勿升級。

## 比較 thinking 開關

```sh
bin/fjord bench --model 9b --thinking compare
python3 -m fjord.diagnose results/<執行目錄>/runs.jsonl
```

把第二行的目錄替換成第一行印出的路徑。單題可用 `bin/fjord run --model 9b --thinking on --case multi`。只測預設提示 A，兩組各暖機一次，按題交替先後順序，共用同一份權重，各任務重新建立訊息。thinking 開啟時，Qwen3.5 模板已包含開始標記，執行器只接收結束標記後的 JSON。推理過程不寫入 raw，推理 tokens 計入每題 1024 的總生成預算。visible_s 計至首段可見答案文字，first_s 計至後端第一個 token。stop=length 歸類 token_limit。測試中若出現錯題，CLI 會在報告寫入後回傳 1。

診斷工具重播評分，排除暖機。executed 只計執行成功的工具，all_csv 計讀齊必要 CSV 的任務，gap_pp 是答錯時所選有效列與最佳列的百分點差。平手選錯 ID 時差距為 0，未作答或選到不存在的列時為 null。重複三次用來看結果是否一致，五道題無法估計一般任務成功率。

simulated_ranking_passes 為離線重算的假設結果。保留原本的工具事件與預算錯誤，只有在模型已讀齊 CSV 且未觸發執行錯誤時，才以實際讀到的內容套用精確分數與 ID 排序。這個數字不能當成模型答題成績。原始 trace 不變。

## 自主百分比計算機

```sh
bin/fjord run --model 9b --calculator on --case ratio
bin/fjord bench --model 9b --suite full --calculator compare
python3 -m fjord.paired results/<執行目錄>/runs.jsonl
```

預設 suite core 保留原五題。full 包含 32 題，新增資料由 scripts/build_cases.py 固定產生並保存在 cases 下。所有題目使用相同中文查詢，變化包含平手、極相近比率、零分、未完成列、跨檔及文字干擾。這是同類任務的測試，無法代表通用 Agent 的能力。

compare 只載入一次模型。A 與 calc 各暖機一次，正式測試每題各三輪。兩組 greedy、thinking 關閉、每題 1024 生成 tokens、180 秒，計算也占 6 次工具額度。calc 多了可選工具與使用說明，模型自行提出 1 至 16 對整數。計算機將每對分子分母依序轉為百分比，顯示至小數點後八位，不接受算式或程式碼。最終排名、平手處理及答案仍由模型完成。

配對報告按同題同輪比較，gained 為 A 錯 calc 對，lost 相反。exactly_read_done_pairs 計算成功呼叫輸入與已讀 done 列完全一致的任務數，包含重複數對，忽略順序。工具計時涵蓋本地執行，模型產生呼叫與處理回覆的時間包含在任務總時間。三輪重複觀察一致性，不視為 96 個獨立題型。
