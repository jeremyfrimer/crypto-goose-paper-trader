from dotenv import load_dotenv
from goose_engine import fetch_and_prepare_universe, select_goose_targets
from llm_arms import run_llm_arms
from paper_broker import STARTING_CASH, load_state, save_state, rebalance_arm, build_dashboard_json

load_dotenv()


def main():
    print("[1/4] Fetching crypto universe & running Crypto Goose 3.92...")
    run_date, latest_df, btc_regime, price_map = fetch_and_prepare_universe("tickers.csv")
    print(f"      As-of date: {run_date} | BTC: ${btc_regime['btc_price']:,.2f} | z_ma: {btc_regime['btc_z_ma']} | Bull: {btc_regime['is_bull']}")

    state = load_state()
    if state.get("last_run_date") == run_date:
        print(f"Already ran for {run_date}; refreshing dashboard.json only.")
        build_dashboard_json(state, price_map)
        return

    if state.get("btc_start_price") is None:
        state["btc_start_price"] = btc_regime["btc_price"]
    btc_equity = STARTING_CASH * (btc_regime["btc_price"] / state["btc_start_price"])

    # Arm 1: Crypto Goose (Quant Only)
    prev_goose = list(state["arms"]["goose"]["positions"].keys())
    goose_targets, goose_slate = select_goose_targets(latest_df, prev_goose)
    goose_notes = (
        f"BTC Bull Gate PASS (z_ma={btc_regime['btc_z_ma']}). Selected {list(goose_targets.keys())}."
        if btc_regime["is_bull"]
        else f"BTC Bull Gate OFF (z_ma={btc_regime['btc_z_ma']} < 0). Holding 100% cash."
    )
    print(f"[2/4] Goose targets: {goose_targets}")

    # Arms 2 & 3: Pure Gemini + Hybrid
    prev_pure = list(state["arms"]["pure_gemini"]["positions"].keys())
    print("[3/4] Running Gemini research, Hybrid, and Pure Gemini arms...")
    llm_out = run_llm_arms(
        run_date=run_date,
        latest_df=latest_df,
        btc_regime=btc_regime,
        goose_slate=goose_slate,
        prev_pure_holdings=prev_pure,
    )
    tel = llm_out["telemetry"]
    print(f"      Hybrid targets: {llm_out['hybrid_targets']}")
    print(f"      Pure Gemini targets: {llm_out['pure_targets']}")
    print(f"      Gemini Juice today: ${tel['cost_usd']:.4f} ({tel['calls']} calls, {tel['search_queries']} searches)")

    # Rebalance all 3 paper portfolios
    print("[4/4] Rebalancing paper portfolios & writing docs/data/dashboard.json...")
    rebalance_arm(state["arms"]["goose"], run_date, goose_targets, price_map, btc_equity, goose_notes)
    rebalance_arm(state["arms"]["hybrid"], run_date, llm_out["hybrid_targets"], price_map, btc_equity, llm_out["hybrid_notes"])
    rebalance_arm(state["arms"]["pure_gemini"], run_date, llm_out["pure_targets"], price_map, btc_equity, llm_out["pure_notes"])

    state["last_run_date"] = run_date
    state["latest_btc_regime"] = btc_regime
    state["latest_assessments"] = llm_out["assessments"]
    state["llm_usage_log"].append({"date": run_date, **tel})

    save_state(state)
    build_dashboard_json(state, price_map)
    print("Done.")


if __name__ == "__main__":
    main()
