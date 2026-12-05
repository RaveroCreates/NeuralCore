# NeuralCore stock research

Python 3.13 and a JDK are required. Install numpy, pandas, pyarrow, requests, torch, scikit-learn, joblib and threadpoolctl. Put java and javac on PATH. The development directory can contain private inputs and is kept outside version control.

From the repository root, run the following with the original V9 and V10 version-one notebooks exported from Kaggle.

    python research/stocks/fetch.py .lab-checks/stock-v11 --v9 v9.ipynb --v10 v10.ipynb
    python research/stocks/prepare.py .lab-checks/stock-v11
    python research/stocks/train.py .lab-checks/stock-v11
    python research/stocks/evaluate.py .lab-checks/stock-v11

The preparation step checks the executed notebook source hashes. It recreates the eight Java heads, original forecasts, costs and trade ledgers, then fits V10's recorded downside MLP. The pinned market revision and industry disclosure revision live in fetch.py. The universe uses the highest-ranked 100 trading EQ securities with INE issuer identifiers from the dated liquidity list. Missing disclosed industry is explicitly flagged. NIFTYBEES supplies investable index returns. The stock and sector features use the published industry group as their sector proxy.

Development starts June 5, 2023 for seven consecutive six-month scoring blocks ending December 4, 2026. The inner six-month window selects the epoch, using every fifth earlier trading session for training. All forward targets must finish before the next split. Three seeds are averaged. Earnings require a verified filing with a publication timestamp, issuer ISIN and year-over-year earnings growth. The optional filings.csv expects isin, publication_time (including offset), verified (1 or 0), earnings_yoy (fraction). The ranking uses the predicted daily cross-sectional percentile. A mean predicted stop probability of at least 0.5 halves the position.

The comparison.csv file and dated predictions, equity curves and trades are under development. Turnover counts gross buys and sales divided by average equity. The matched-cash sizing control is calibrated ex post as a diagnostic. The best-trade stress omits the selected order and replays subsequent cash. Selection uses highest after-cost development P&L, then lowest drawdown. The frozen directory records the chosen ensemble, V9 parameters, input transforms, file hashes and selection results.

## Operating the paper test

The Windows task **NeuralCore V11 NSE paper test** polls every 30 minutes while the PC is awake, connected and signed in. Each strategy starts with ₹10,000 of simulated capital. The runner verifies the frozen weights and core strategy code. It downloads dated prices and delivery data from the same publisher used for development and applies industry disclosures available by the close. If publication of a monthly universe lags, it rebuilds the top 200 from turnover at the first monthly close and checks the method against the last published top 200 before selecting equities. Historical corporate-action adjustments are linked to the marks already stored in the paper ledger.

The current status is in `.lab-checks/stock-v11/paper-status.json`. The SQLite database holds the experiment identity, timestamped scores, closing marks, equity reports and trade ledgers. The daily inputs and source revisions are retained under `paper-inputs`. The runner requires a completed close and records it by 09:15 IST the next calendar day. A missed capture flags the experiment for review. The first mature decision includes estimated liquidation costs. The scheduler retains that decision.

    python research/stocks/run_paper.py .lab-checks/stock-v11
    python research/stocks/check_paper.py .lab-checks/stock-v11
    python research/stocks/verify_v10.py .lab-checks/stock-v11

The verification command reads the original Kaggle export tables from `original-v10` and compares the recreated trades, position sizes, opportunities, validation epochs and aggregate metrics. The paper check uses an isolated database for historical closes. To reinstall the task, run `research/stocks/install-paper-task.ps1 -Workspace .lab-checks/stock-v11` with the workspace's Python environment installed in `runtime`.
