# Crypto Goose — Automated Paper Trader & Dashboard

Runs daily at **00:15 UTC** via GitHub Actions and publishes a live dashboard on **GitHub Pages** comparing three $10,000 paper portfolios against **BTC-USD**:

1. **Crypto Goose 3.92 (Quant Only):** 2-month channel, 14-day hold, 80d MA, `port_size = 4` equal weight, `keep_rank = 12`, `3%` deadband, `20 bps/side` fees, and `BTC z_ma >= 0.0` macro bull gate.
2. **Goose + Gemini Hybrid:** Takes Goose's active hold slate, runs Gemini web-grounded research on each coin, vetoes severe risk flags (hacks, delistings, major unlocks, regulatory shocks), and backfills up to 4 clean coins.
3. **Pure Gemini (LLM Only):** Goose-blind 0-to-4 coin portfolio using Gemini + Google Search grounding + objective market Fact Sheets with anti-churn hysteresis.

## 5-Minute GitHub Setup

1. **Create a new GitHub repository** (public or private) and push all files from this folder to `main`.
2. **Add your Gemini API key:**
   - Go to **Settings → Secrets and variables → Actions → Secrets** → **New repository secret**
   - Name: `GEMINI_API_KEY` | Value: your Gemini API key.
   - *(Optional)* Under **Variables**, set `GEMINI_MODEL` (defaults to `gemini-2.5-flash`) and pricing vars (`GEMINI_PRICE_IN_PER_1M`, `GEMINI_PRICE_OUT_PER_1M`, `GEMINI_PRICE_PER_SEARCH`) if you switch models.
3. **Enable GitHub Actions write permissions:**
   - Go to **Settings → Actions → General → Workflow permissions** → select **Read and write permissions** → **Save**.
4. **Enable GitHub Pages (your live dashboard):**
   - Go to **Settings → Pages → Build and deployment** → Source: **Deploy from a branch** → Branch: **`main`**, Folder: **`/docs`** → **Save**.
   - Your dashboard will be live at `https://<your-username>.github.io/<your-repo>/`.
5. **Run Day 1 immediately:**
   - Go to the **Actions** tab → click **Daily Crypto Goose Paper Trader** → **Run workflow**.
