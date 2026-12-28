import os
import json
from datetime import datetime, timedelta, timezone

STARTING_CASH = 10000.0
COST_BPS_PER_SIDE = 20.0
DEADBAND_PCT = 3.0
ARM_KEYS = ("goose", "hybrid", "pure_gemini")


def _default_state() -> dict:
    arms = {}
    for k in ARM_KEYS:
        arms[k] = {
            "cash": STARTING_CASH,
            "positions": {},   # ticker -> {qty, avg_entry_price, entry_date}
            "equity_history": [],  # [{date, equity, cash, exposure_pct, btc_equity}]
            "trades": [],      # [{date, side, ticker, qty, price, notional, fee, reason}]
            "last_notes": "",
        }
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "btc_start_price": None,
        "arms": arms,
        "llm_usage_log": [],   # [{date, model, tokens_in, tokens_out, search_queries, calls, cost_usd, status}]
        "latest_assessments": {},
        "latest_btc_regime": {},
        "last_run_date": None,
    }


def load_state(path: str = "state/paper_state.json") -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return _default_state()


def save_state(state: dict, path: str = "state/paper_state.json") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def mark_to_market(arm_state: dict, price_map: dict[str, float]) -> float:
    eq = float(arm_state["cash"])
    for t, pos in arm_state["positions"].items():
        px = price_map.get(t, pos["avg_entry_price"])
        eq += float(pos["qty"]) * float(px)
    return eq


def rebalance_arm(
    arm_state: dict,
    run_date: str,
    target_weights: dict[str, float],
    price_map: dict[str, float],
    btc_equity: float,
    notes: str = "",
) -> dict:
    """
    Executes paper trades to move arm_state toward target_weights:
      - Charges COST_BPS_PER_SIDE (20 bps) on every buy & sell leg.
      - Applies DEADBAND_PCT (3%) on retained holdings so tiny drift doesn't churn.
      - Records every executed trade in arm_state["trades"].
      - Appends daily equity snapshot to arm_state["equity_history"].
    """
    fee_rate = COST_BPS_PER_SIDE / 10000.0
    deadband_dec = DEADBAND_PCT / 100.0
    total_eq = mark_to_market(arm_state, price_map)
    if total_eq <= 0:
        return arm_state

    # 1. Sell positions no longer in target_weights first
    for t in list(arm_state["positions"].keys()):
        if t not in target_weights or target_weights[t] <= 0:
            pos = arm_state["positions"].pop(t)
            px = float(price_map.get(t, pos["avg_entry_price"]))
            notional = float(pos["qty"]) * px
            fee = notional * fee_rate
            arm_state["cash"] += (notional - fee)
            arm_state["trades"].append({
                "date": run_date,
                "side": "SELL",
                "ticker": t,
                "qty": round(float(pos["qty"]), 6),
                "price": round(px, 6),
                "notional": round(notional, 2),
                "fee": round(fee, 2),
                "reason": "Exit signal / rotated out",
            })

    # Recompute equity after full exits
    total_eq = mark_to_market(arm_state, price_map)

    # 2. Trim overweight retained positions (outside deadband)
    for t, tw in target_weights.items():
        if t in arm_state["positions"] and t in price_map:
            pos = arm_state["positions"][t]
            px = float(price_map[t])
            curr_val = float(pos["qty"]) * px
            curr_w = curr_val / total_eq if total_eq > 0 else 0.0
            if (curr_w - tw) >= deadband_dec:
                target_val = tw * total_eq
                sell_val = curr_val - target_val
                sell_qty = sell_val / px
                fee = sell_val * fee_rate
                pos["qty"] = max(0.0, float(pos["qty"]) - sell_qty)
                arm_state["cash"] += (sell_val - fee)
                arm_state["trades"].append({
                    "date": run_date,
                    "side": "SELL",
                    "ticker": t,
                    "qty": round(sell_qty, 6),
                    "price": round(px, 6),
                    "notional": round(sell_val, 2),
                    "fee": round(fee, 2),
                    "reason": "Rebalance trim (>3% deadband)",
                })

    # 3. Buy new entrants or top-up underweight positions (outside deadband)
    total_eq = mark_to_market(arm_state, price_map)
    for t, tw in target_weights.items():
        if tw <= 0 or t not in price_map:
            continue
        px = float(price_map[t])
        is_new = t not in arm_state["positions"]
        curr_val = float(arm_state["positions"][t]["qty"]) * px if not is_new else 0.0
        curr_w = curr_val / total_eq if total_eq > 0 else 0.0

        if is_new or (tw - curr_w) >= deadband_dec:
            desired_val = tw * total_eq - curr_val
            max_affordable = arm_state["cash"] / (1.0 + fee_rate)
            buy_val = min(desired_val, max_affordable)
            if buy_val >= 10.0:  # Minimum $10 notional
                buy_qty = buy_val / px
                fee = buy_val * fee_rate
                arm_state["cash"] -= (buy_val + fee)
                if is_new:
                    arm_state["positions"][t] = {
                        "qty": buy_qty,
                        "avg_entry_price": px,
                        "entry_date": run_date,
                    }
                else:
                    old_q = float(arm_state["positions"][t]["qty"])
                    old_p = float(arm_state["positions"][t]["avg_entry_price"])
                    new_q = old_q + buy_qty
                    arm_state["positions"][t]["avg_entry_price"] = (old_q * old_p + buy_qty * px) / new_q
                    arm_state["positions"][t]["qty"] = new_q

                arm_state["trades"].append({
                    "date": run_date,
                    "side": "BUY",
                    "ticker": t,
                    "qty": round(buy_qty, 6),
                    "price": round(px, 6),
                    "notional": round(buy_val, 2),
                    "fee": round(fee, 2),
                    "reason": "New entry" if is_new else "Rebalance add (>3% deadband)",
                })

    final_eq = mark_to_market(arm_state, price_map)
    invested_val = final_eq - float(arm_state["cash"])
    exp_pct = round((invested_val / final_eq) * 100.0, 1) if final_eq > 0 else 0.0

    # Upsert today's equity snapshot
    hist = [h for h in arm_state["equity_history"] if h["date"] != run_date]
    hist.append({
        "date": run_date,
        "equity": round(final_eq, 2),
        "cash": round(float(arm_state["cash"]), 2),
        "exposure_pct": exp_pct,
        "btc_equity": round(btc_equity, 2),
    })
    arm_state["equity_history"] = hist
    arm_state["last_notes"] = notes
    return arm_state


def build_dashboard_json(state: dict, price_map: dict[str, float], out_path: str = "docs/data/dashboard.json") -> dict:
    # 30-day rolling Gemini Juice ($ USD)
    today_dt = datetime.strptime(state["last_run_date"], "%Y-%m-%d") if state.get("last_run_date") else datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff_30d = (today_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    logs_30d = [r for r in state.get("llm_usage_log", []) if r.get("date", "") >= cutoff_30d]

    juice_30d_usd = round(sum(float(r.get("cost_usd", 0.0)) for r in logs_30d), 4)
    juice_30d_calls = sum(int(r.get("calls", 0)) for r in logs_30d)
    juice_30d_tokens = sum(int(r.get("tokens_in", 0)) + int(r.get("tokens_out", 0)) for r in logs_30d)
    juice_30d_searches = sum(int(r.get("search_queries", 0)) for r in logs_30d)

    def _calc_cagr_pct(equity_history: list, end_val: float, start_val: float) -> float | None:
        if not equity_history or start_val <= 0 or end_val <= 0:
            return None
        first_dt = datetime.strptime(equity_history[0]["date"], "%Y-%m-%d")
        last_dt = datetime.strptime(equity_history[-1]["date"], "%Y-%m-%d")
        days = (last_dt - first_dt).days
        if days < 7:
            return None  # Wait 7 days so Day-1 fees don't distort annualized CAGR
        years = days / 365.25
        return round((((end_val / start_val) ** (1.0 / years)) - 1.0) * 100.0, 1)

    # BTC benchmark return & CAGR
    btc_start = state.get("btc_start_price")
    btc_now = state.get("latest_btc_regime", {}).get("btc_price")
    btc_ret_pct = round(((btc_now / btc_start) - 1.0) * 100.0, 2) if (btc_start and btc_now) else 0.0
    ref_hist = state["arms"]["goose"]["equity_history"]
    btc_cagr_pct = _calc_cagr_pct(ref_hist, btc_now, btc_start) if (btc_start and btc_now) else None

    arms_summary = {}
    all_recent_trades = []
    assessments = state.get("latest_assessments", {})

    for k in ARM_KEYS:
        a = state["arms"][k]
        eq_now = mark_to_market(a, price_map)
        ret_pct = round(((eq_now / STARTING_CASH) - 1.0) * 100.0, 2)
        alpha_vs_btc = round(ret_pct - btc_ret_pct, 2)

        # Max drawdown
        eq_vals = [h["equity"] for h in a["equity_history"]]
        max_dd = 0.0
        peak = STARTING_CASH
        for v in eq_vals:
            if v > peak:
                peak = v
            dd = ((v / peak) - 1.0) * 100.0
            if dd < max_dd:
                max_dd = dd

        holdings = []
        for t, pos in a["positions"].items():
            px = float(price_map.get(t, pos["avg_entry_price"]))
            val = float(pos["qty"]) * px
            w_pct = round((val / eq_now) * 100.0, 1) if eq_now > 0 else 0.0
            pnl_pct = round(((px / float(pos["avg_entry_price"])) - 1.0) * 100.0, 2)
            asm = assessments.get(t, {})
            holdings.append({
                "ticker": t,
                "weight_pct": w_pct,
                "entry_price": round(float(pos["avg_entry_price"]), 6),
                "current_price": round(px, 6),
                "entry_date": pos["entry_date"],
                "pnl_pct": pnl_pct,
                "risk_flag": asm.get("risk_flag", "—"),
                "prob_beat_btc_14d": asm.get("prob_beat_btc_14d"),
                "rationale": asm.get("rationale", ""),
            })
        holdings.sort(key=lambda x: x["weight_pct"], reverse=True)

        for tr in a["trades"][-30:]:
            all_recent_trades.append({"arm": k, **tr})

        cagr_pct = _calc_cagr_pct(a["equity_history"], eq_now, STARTING_CASH)

        arms_summary[k] = {
            "equity": round(eq_now, 2),
            "cash": round(float(a["cash"]), 2),
            "return_pct": ret_pct,
            "cagr_pct": cagr_pct,
            "alpha_vs_btc_pct": alpha_vs_btc,
            "max_dd_pct": round(max_dd, 2),
            "exposure_pct": a["equity_history"][-1]["exposure_pct"] if a["equity_history"] else 0.0,
            "last_notes": a.get("last_notes", ""),
            "holdings": holdings,
            "equity_history": a["equity_history"],
        }

    all_recent_trades.sort(key=lambda x: (x["date"], x["arm"]), reverse=True)

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "last_run_date": state.get("last_run_date"),
        "starting_cash": STARTING_CASH,
        "btc_regime": state.get("latest_btc_regime", {}),
        "btc_return_pct": btc_ret_pct,
        "btc_cagr_pct": btc_cagr_pct,
        "gemini_juice_30d": {
            "cost_usd": juice_30d_usd,
            "calls": juice_30d_calls,
            "tokens": juice_30d_tokens,
            "searches": juice_30d_searches,
            "model": logs_30d[-1]["model"] if logs_30d else "—",
        },
        "arms": arms_summary,
        "recent_trades": all_recent_trades[:60],
        "llm_usage_recent": state.get("llm_usage_log", [])[-14:][::-1],
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
