import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import yfinance as yf
from scipy.stats import linregress
from pygam import LinearGAM, s

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.simplefilter(action="ignore", category=FutureWarning)

# --- Crypto Goose 3.92 Locked Parameters ---
BENCHMARK_TICKER = "BTC-USD"
PORTFOLIO_SIZE = 4
KEEP_RANK_BUFFER = 12
FORECAST_DAYS = 14
CHANNEL_DURATION_MONTHS = 2
MA_WINDOW = 80
ATR_SHORT = 5
ATR_LONG = 20
WFA_YEARS = 7.0
GAM_SPLINES = 8
GAM_LAMBDA = 10000.0
MIN_RATE = 150.0
MAX_RATE = 999.0
MIN_Z = 10.0
MAX_Z = 999.0
BTC_MIN_Z_MA = 0.0
BTC_GATE_MA = 150
HISTORY_START_YEAR = 2015

# Data Cleaning Constants
MIN_LAUNCH_BURN_IN_DAYS = 7
MAX_GAP_DAYS = 7
REVERT_UP_FACTOR = 3.0
REVERT_DOWN_FACTOR = 0.25
REVERT_LOOKAHEAD_DAYS = 5
REVERT_TOL_LOG10 = 0.30
STRUCTURAL_BREAK_UP_PCT = 300.0
CORPSE_DD_RATIO = 0.001
MAX_WICK_UP_RATIO = 2.5
MIN_WICK_DN_RATIO = 0.40

GAM_COLUMNS = ["z", "rate", "z_ma", "rel_vol", "width"]


def _to_naive_dates(series_or_index):
    dt = pd.to_datetime(series_or_index, errors="coerce")
    if isinstance(dt, pd.DatetimeIndex):
        if dt.tz is not None:
            dt = dt.tz_localize(None)
        return dt.normalize()
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def clean_crypto_segments(df_raw: pd.DataFrame, coin: str):
    df = df_raw.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]
    if "date" not in df.columns and "index" in df.columns:
        df.rename(columns={"index": "date"}, inplace=True)
    if "close" not in df.columns:
        return []

    df["date"] = _to_naive_dates(df["date"])
    for col in ["open", "high", "low", "close", "adj_close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["adj_close"] = df["close"]
    for col in ["open", "high", "low"]:
        if col not in df.columns:
            df[col] = df["close"]

    df.dropna(subset=["date", "close", "high", "low"], inplace=True)
    df = df[(df["close"] > 0) & (df["high"] > 0) & (df["low"] > 0)]
    df.drop_duplicates(subset=["date"], keep="last", inplace=True)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if df.empty:
        return []

    if "volume" in df.columns and (df["volume"] > 0).any():
        first_vol_idx = int(df.index[df["volume"] > 0][0])
        if first_vol_idx > 0:
            df = df.iloc[first_vol_idx:].reset_index(drop=True)

    if len(df) > MIN_LAUNCH_BURN_IN_DAYS:
        df = df.iloc[MIN_LAUNCH_BURN_IN_DAYS:].reset_index(drop=True)
    else:
        return []

    # Drop unconfirmed 0-vol tail glitch
    if len(df) >= 2 and "volume" in df.columns:
        last_vol = df.loc[len(df) - 1, "volume"]
        last_ratio = df.loc[len(df) - 1, "close"] / df.loc[len(df) - 2, "close"]
        if pd.notna(last_vol) and last_vol == 0 and (last_ratio <= REVERT_DOWN_FACTOR or last_ratio >= REVERT_UP_FACTOR):
            df = df.iloc[:-1].reset_index(drop=True)

    # Repair 1-to-5 day reverting spikes/drops
    prices = df["close"].values.astype(float).copy()
    n = len(prices)
    i = 1
    while i < n:
        prev_p = prices[i - 1]
        if prev_p <= 0:
            i += 1
            continue
        ratio = prices[i] / prev_p
        if ratio >= REVERT_UP_FACTOR or ratio <= REVERT_DOWN_FACTOR:
            reverted_at = None
            max_j = min(n - 1, i + REVERT_LOOKAHEAD_DAYS)
            for j in range(i + 1, max_j + 1):
                if prices[j] > 0 and abs(np.log10(prices[j] / prev_p)) <= REVERT_TOL_LOG10:
                    reverted_at = j
                    break
            if reverted_at is not None:
                p_start = prices[i - 1]
                p_end = prices[reverted_at]
                for k in range(i, reverted_at):
                    frac = (k - (i - 1)) / float(reverted_at - (i - 1))
                    new_p = 10.0 ** (np.log10(p_start) * (1.0 - frac) + np.log10(p_end) * frac)
                    prices[k] = new_p
                    df.loc[k, ["open", "high", "low", "close", "adj_close"]] = new_p
                i = reverted_at + 1
                continue
        i += 1

    df["close"] = prices
    df["adj_close"] = prices

    # Clip bad OHLC wicks
    body_hi = np.maximum(df["open"].fillna(df["close"]), df["close"])
    body_lo = np.minimum(df["open"].fillna(df["close"]), df["close"])
    df.loc[df["high"] > (body_hi * MAX_WICK_UP_RATIO), "high"] = body_hi * 1.15
    df.loc[df["low"] < (body_lo * MIN_WICK_DN_RATIO), "low"] = body_lo * 0.85
    df["high"] = np.maximum(df["high"], body_hi)
    df["low"] = np.minimum(df["low"], body_lo)

    # Truncate zombie dust after >=99.9% permanent collapse
    cum_peak = df["close"].cummax()
    is_corpse = df["close"] < (cum_peak * CORPSE_DD_RATIO)
    if is_corpse.any():
        first_corpse_idx = int(is_corpse.idxmax())
        if first_corpse_idx + 1 < len(df):
            df = df.iloc[: first_corpse_idx + 1].reset_index(drop=True)

    # Split on non-reverting > +300% jumps or >7-day data gaps
    day_gaps = df["date"].diff().dt.days.fillna(1)
    day_rets_pct = df["close"].pct_change().fillna(0.0) * 100.0
    split_indices = [0]
    for idx in range(1, len(df)):
        if day_gaps.iloc[idx] > MAX_GAP_DAYS or day_rets_pct.iloc[idx] > STRUCTURAL_BREAK_UP_PCT:
            split_indices.append(idx)
    split_indices.append(len(df))

    return [
        df.iloc[split_indices[s_i]: split_indices[s_i + 1]].copy()
        for s_i in range(len(split_indices) - 1)
        if (split_indices[s_i + 1] - split_indices[s_i]) >= 2
    ]


def fetch_and_prepare_universe(tickers_csv_path: str = "tickers.csv"):
    """
    Downloads daily OHLCV for all tickers in tickers.csv via yfinance,
    runs the 3.92 cleaner + indicators, trains the LinearGAM, and returns:
      - latest_date (str YYYY-MM-DD)
      - latest_df (DataFrame of active coins on latest_date with indicators & wfa_pred)
      - btc_regime (dict with btc_price, btc_z_ma, is_bull)
      - price_map (dict ticker -> latest closed price)
    """
    ticker_df = pd.read_csv(tickers_csv_path)
    ticker_df["end_date"] = ticker_df["end_date"].fillna("2099-01-01")
    ticker_df["start_date"] = pd.to_datetime(ticker_df["start_date"])
    ticker_df["end_date"] = pd.to_datetime(ticker_df["end_date"])

    # Use strictly completed UTC daily candles (yesterday UTC)
    today_utc = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    cutoff_date = today_utc - pd.Timedelta(days=1)

    days_window = int(round(CHANNEL_DURATION_MONTHS * 365 / 12))
    history_start = pd.Timestamp(f"{HISTORY_START_YEAR}-01-01")

    frames = []
    failed = []
    for _, trow in ticker_df.iterrows():
        coin = str(trow["ticker"]).strip()
        try:
            raw = yf.download(coin, start=f"{HISTORY_START_YEAR}-01-01", interval="1d", progress=False, auto_adjust=False)
            if raw is None or raw.empty:
                failed.append(coin)
                continue
            raw.reset_index(inplace=True)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw.rename(
                columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume"},
                inplace=True,
                errors="ignore",
            )
        except Exception:
            failed.append(coin)
            continue

        segments = clean_crypto_segments(raw, coin)
        filter_start = max(history_start, pd.to_datetime(trow["start_date"]))
        filter_end = min(cutoff_date, pd.to_datetime(trow["end_date"]))

        for seg_idx, seg_df in enumerate(segments):
            df = seg_df.copy()
            df.set_index("date", inplace=True)
            df.sort_index(inplace=True)
            df = df[df.index <= cutoff_date]
            if len(df) < MA_WINDOW:
                continue

            df["ma_base"] = df["adj_close"].rolling(window=MA_WINDOW).mean()
            df["ma_resid"] = df["adj_close"] - df["ma_base"]
            df["ma_std"] = df["ma_resid"].rolling(window=days_window).std()
            df["z_ma"] = df["ma_resid"] / df["ma_std"].replace(0, np.nan)

            df["tr"] = pd.concat([
                df["high"] - df["low"],
                (df["high"] - df["adj_close"].shift(1)).abs(),
                (df["low"] - df["adj_close"].shift(1)).abs(),
            ], axis=1).max(axis=1)
            df["rel_vol"] = (
                df["tr"].rolling(window=ATR_SHORT).mean()
                / df["tr"].rolling(window=ATR_LONG).mean().replace(0, np.nan)
            ).fillna(1.0)

            df["vol_usd_20d"] = (df["adj_close"] * df.get("volume", pd.Series(0.0, index=df.index))).rolling(20).mean()
            df["ret_7d_pct"] = (df["adj_close"] / df["adj_close"].shift(7) - 1.0) * 100.0
            df["ret_30d_pct"] = (df["adj_close"] / df["adj_close"].shift(30) - 1.0) * 100.0

            cols_keep = ["adj_close", "z_ma", "rel_vol", "vol_usd_20d", "ret_7d_pct", "ret_30d_pct"]
            df_daily = df.resample("D")[cols_keep].last().ffill()
            df_daily = df_daily[df_daily.index <= min(cutoff_date, df.index.max())]
            df_daily["ticker"] = coin
            df_daily["status"] = str(trow.get("status", "active"))
            df_daily["seg_id"] = seg_idx
            df_daily.reset_index(inplace=True)
            df_daily["log_px"] = np.log10(df_daily["adj_close"])

            ratio = df_daily["adj_close"].shift(-FORECAST_DAYS) / df_daily["adj_close"]
            df_daily["forecast_target"] = (np.power(ratio.clip(lower=1e-9), 1.0 / FORECAST_DAYS) * 100.0) - 100.0

            n_rows = len(df_daily)
            slopes = np.full(n_rows, np.nan)
            zs = np.full(n_rows, np.nan)
            widths = np.full(n_rows, np.nan)
            log_prices = df_daily["log_px"].values

            if n_rows > days_window:
                Y = sliding_window_view(log_prices[:-1], days_window)
                x = np.arange(days_window, dtype=float)
                x_mean = (days_window - 1) / 2.0
                xc = x - x_mean
                sxx = np.dot(xc, xc)
                y_means = Y.mean(axis=1)
                sl = (Y @ xc) / sxx
                intercept = y_means - sl * x_mean
                preds = sl * days_window + intercept
                stds = (Y - (intercept[:, None] + sl[:, None] * x[None, :])).std(axis=1)
                slopes[days_window:] = sl
                pos_mask = stds > 0
                z_out = np.zeros_like(stds)
                w_out = np.full_like(stds, np.nan)
                z_out[pos_mask] = ((log_prices[days_window:][pos_mask] - preds[pos_mask]) / stds[pos_mask]) * 10.0
                w_out[pos_mask] = stds[pos_mask] * 100.0
                zs[days_window:] = z_out
                widths[days_window:] = w_out

            df_daily["slope"] = slopes
            df_daily["rate"] = slopes * 7.0 * 365.0 * 100.0
            df_daily["z"] = zs
            df_daily["width"] = widths
            df_daily = df_daily[(df_daily["date"] >= filter_start) & (df_daily["date"] <= filter_end)]
            if not df_daily.empty:
                frames.append(df_daily)

    if not frames:
        raise RuntimeError(f"No crypto data downloaded. Failed: {failed[:10]}")

    var_df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    latest_dt = var_df["date"].max()

    # Entry & Hold Signals
    var_df["entry_signal"] = (
        (var_df["rate"] >= MIN_RATE) & (var_df["rate"] <= MAX_RATE) &
        (var_df["z"] >= MIN_Z) & (var_df["z"] <= MAX_Z)
    )
    var_df["entry_1_0"] = np.where(var_df["entry_signal"], 1, 0)
    var_df["hold_signal"] = var_df.groupby(["ticker", "seg_id"])["entry_1_0"].transform(
        lambda x: np.where(x.rolling(FORECAST_DAYS, min_periods=1).sum() > 0, 1, 0)
    )

    # BTC Macro Bull Gate (decoupled 150d MA; coin-level MA_WINDOW stays 80d)
    btc_rows = (
        var_df[var_df["ticker"] == BENCHMARK_TICKER][["date", "adj_close"]]
        .drop_duplicates("date")
        .sort_values("date")
        .copy()
    )
    btc_rows["btc_ma"] = btc_rows["adj_close"].rolling(window=BTC_GATE_MA).mean()
    btc_rows["btc_resid"] = btc_rows["adj_close"] - btc_rows["btc_ma"]
    btc_rows["btc_std"] = btc_rows["btc_resid"].rolling(window=days_window).std()
    btc_rows["btc_z_ma"] = btc_rows["btc_resid"] / btc_rows["btc_std"].replace(0, np.nan)

    btc_latest = btc_rows[btc_rows["date"] == latest_dt]
    if btc_latest.empty:
        btc_latest = btc_rows.tail(1)
    btc_price = float(btc_latest["adj_close"].iloc[0])
    btc_z_ma = float(btc_latest["btc_z_ma"].iloc[0]) if pd.notna(btc_latest["btc_z_ma"].iloc[0]) else 0.0
    is_btc_bull = bool(btc_z_ma >= BTC_MIN_Z_MA)

    btc_bull_map = btc_rows.set_index("date")["btc_z_ma"] >= BTC_MIN_Z_MA
    var_df["hold_signal"] = np.where(var_df["date"].map(btc_bull_map).fillna(False), var_df["hold_signal"], 0)

    # Train LinearGAM (7-year rolling window, strict 14-day embargo)
    train_cutoff = latest_dt - pd.Timedelta(days=FORECAST_DAYS)
    train_start = train_cutoff - pd.Timedelta(days=WFA_YEARS * 365.25)
    train_df = var_df[
        (var_df["date"] < train_cutoff) &
        (var_df["date"] >= train_start) &
        (var_df["rate"] >= MIN_RATE)
    ].dropna(subset=GAM_COLUMNS + ["forecast_target"])

    X_train = train_df[GAM_COLUMNS].values.astype(float)
    y_train_log = np.log1p(np.maximum(train_df["forecast_target"].values, -99.0) / 100.0)
    valid = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train_log)
    X_train, y_train_log = X_train[valid], y_train_log[valid]

    formula = (
        s(0, n_splines=GAM_SPLINES, lam=GAM_LAMBDA, constraints="monotonic_inc") +
        s(1, n_splines=GAM_SPLINES, lam=GAM_LAMBDA, constraints="monotonic_inc") +
        s(2, n_splines=GAM_SPLINES, lam=GAM_LAMBDA, constraints="monotonic_inc") +
        s(3, n_splines=GAM_SPLINES, lam=GAM_LAMBDA, constraints="none") +
        s(4, n_splines=GAM_SPLINES, lam=GAM_LAMBDA, constraints="none")
    )
    model = LinearGAM(formula).fit(X_train, y_train_log)

    # Score active coins on latest_dt
    active_latest = var_df[(var_df["status"] == "active") & (var_df["date"] == latest_dt)].copy()
    X_live = active_latest[GAM_COLUMNS].values.astype(float)
    valid_live = np.isfinite(X_live).all(axis=1)
    preds = np.full(len(active_latest), np.nan)
    if valid_live.any():
        preds[valid_live] = (np.exp(model.predict(X_live[valid_live])) - 1.0) * 100.0
    active_latest["wfa_pred"] = preds
    active_latest.sort_values(by=["hold_signal", "wfa_pred"], ascending=[False, False], inplace=True)

    price_map = dict(zip(active_latest["ticker"], active_latest["adj_close"].astype(float)))
    btc_regime = {
        "date": latest_dt.strftime("%Y-%m-%d"),
        "btc_price": round(btc_price, 2),
        "btc_z_ma": round(btc_z_ma, 3),
        "is_bull": is_btc_bull,
        "failed_downloads": len(failed),
    }
    return latest_dt.strftime("%Y-%m-%d"), active_latest, btc_regime, price_map


def select_goose_targets(latest_df: pd.DataFrame, prev_holdings: list[str]) -> tuple[dict[str, float], list[dict]]:
    """
    Exact 3.92 Goose target weights (port_size=4, equal weight, cash-scaled, keep_rank=12 hysteresis).
    Returns (target_weights_dict, ranked_holds_list_for_hybrid).
    """
    holds = latest_df[(latest_df["hold_signal"] == 1) & latest_df["wfa_pred"].notna()].copy()
    holds.sort_values(by="wfa_pred", ascending=False, inplace=True)
    if holds.empty:
        return {}, []

    tickers = holds["ticker"].tolist()
    prev_set = set(prev_holdings)
    chosen = []

    # Step 1: Keep incumbents within KEEP_RANK_BUFFER
    for t in tickers[:KEEP_RANK_BUFFER]:
        if t in prev_set and len(chosen) < PORTFOLIO_SIZE:
            chosen.append(t)

    # Step 2: Fill remaining slots from highest-ranked non-held holds
    for t in tickers:
        if t not in chosen and len(chosen) < PORTFOLIO_SIZE:
            chosen.append(t)

    cnt = len(chosen)
    exp = min(1.0, cnt / float(PORTFOLIO_SIZE))
    w = exp / cnt if cnt > 0 else 0.0
    weights = {t: round(w, 6) for t in chosen}

    slate = []
    for rank_idx, (_, r) in enumerate(holds.head(12).iterrows(), start=1):
        slate.append({
            "ticker": r["ticker"],
            "gam_rank": rank_idx,
            "wfa_pred": round(float(r["wfa_pred"]), 3),
            "price": round(float(r["adj_close"]), 6),
            "ret_7d_pct": round(float(r["ret_7d_pct"]), 2) if pd.notna(r["ret_7d_pct"]) else None,
            "ret_30d_pct": round(float(r["ret_30d_pct"]), 2) if pd.notna(r["ret_30d_pct"]) else None,
            "z_ma": round(float(r["z_ma"]), 2) if pd.notna(r["z_ma"]) else None,
        })
    return weights, slate
