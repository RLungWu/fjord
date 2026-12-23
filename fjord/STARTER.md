# Fjord
在 Liang 的 M5 MacBook Air 24GB 上，讓盡可能大的本地語言模型穩定完成多步工具任務。第一個畫面是一個 CLI，同時顯示工具呼叫、回答與效能。

## 開始
將本目錄的內容放在 fjord repo 根目錄，保留已有檔案與 Git 歷史。在 Mac 上以 Codex 開啟，貼入 KICKOFF.md 全文。已有同名文件時先合併。SPEC.md 定義實驗，AGENTS.md 定義工作方式。
目前是開發起點，含可執行的離線評分器。推理後端和 CLI 待實作。

## 試跑評分器（Python 3）
在根目錄執行 python3 scripts/score.py fixtures/runs.csv examples/pass.json，預期 PASS。將 pass.json 換成 fail.json，預期 FAIL 並回傳 1。兩者都是合成紀錄。
