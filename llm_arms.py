import os
import json
import time
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
PRICE_PER_1M_INPUT = float(os.getenv("GEMINI_PRICE_IN_PER_1M", "0.30"))
PRICE_PER_1M_OUTPUT = float(os.getenv("GEMINI_PRICE_OUT_PER_1M", "2.50"))
PRICE_PER_SEARCH = float(os.getenv("GEMINI_PRICE_PER_SEARCH", "0.014"))

PORTFOLIO_SIZE = 4


class CoinAssessment(BaseModel):
    ticker: str = Field(description="Yahoo Finance crypto ticker, e.g., SOL-USD")
    prob_beat_btc_14d: float = Field(ge=0.0, le=1.0, description="Calibrated probability of beating BTC-USD over next 14 days (0.0 to 1.0)")
    fundamental_score: int = Field(ge=1, le=5, description="1=severe risk/weak, 3=neutral, 5=strong catalyst/adoption")
    confidence: int = Field(ge=1, le=5, description="1=low info, 5=high conviction")
    risk_flag: Literal[
        "none",
        "hack_or_exploit",
        "delisting_risk",
        "major_token_unlock",
        "regulatory_or_legal",
        "network_outage",
        "other",
    ] = Field(description="Primary near-term crypto risk flag, or 'none'")
    rationale: str = Field(description="1-2 concise sentences citing concrete recent catalysts or risks")


class HybridSelection(BaseModel):
    selected_tickers: List[str] = Field(description="Up to 4 tickers selected from the Goose hold slate")
    dropped_from_top4: List[str] = Field(default_factory=list, description="Any Goose Top-4 tickers vetoed due to risk/weakness")
    notes: str = Field(description="1-2 sentence summary of hybrid adjustments")


class PureGeminiSelection(BaseModel):
    selected_tickers: List[str] = Field(description="0 to 4 tickers from the provided candidate pool (return [] to stay 100% cash)")
    notes: str = Field(description="1-2 sentence summary of market regime, rotations, and conviction")


RESEARCH_SYS = """You are a disciplined, base-rate-calibrated crypto research analyst.
Given a crypto ticker, an as-of date, and trailing market metrics, use Google Search to check
the last 14-30 days of news, protocol upgrades, TVL/adoption trends, exchange listings/delistings,
major token unlocks, hacks/exploits, and regulatory actions.

Rules:
- Anchor near 0.50; short-term crypto outperformance vs BTC is noisy.
- Only assign prob_beat_btc_14d < 0.30 or > 0.70 when concrete, verifiable catalysts or risks justify it.
- Flag severe risks accurately (hack_or_exploit, delisting_risk, major_token_unlock, regulatory_or_legal, network_outage).
- Return valid JSON matching the schema."""

HYBRID_SYS = """You are a disciplined crypto portfolio manager refining the quantitative Crypto Goose Top-4
using blinded Gemini research.

Rules:
- Start with the Goose Top 4 (gam_rank 1 to 4).
- Keep Goose Top-4 coins by default unless research flags a severe risk_flag
  (hack_or_exploit, delisting_risk, major_token_unlock, regulatory_or_legal, network_outage)
  OR clearly weak outlook (prob_beat_btc_14d < 0.42 with concrete headwinds).
- Replace any dropped Top-4 coin with the highest-ranked clean candidate from gam_rank 5..12.
- Select up to 4 distinct tickers from the provided slate. Sizing is equal-weight deterministic."""

PURE_GEMINI_SYS = """You are an independent crypto portfolio manager running a concentrated 0-to-4 coin
spot portfolio designed to beat BTC-USD and a quantitative momentum benchmark over 14-day horizons.

Rules:
- You are given the current BTC regime (price & z_ma vs 80d MA), your current incumbent holdings,
  and a researched candidate pool of liquid crypto assets.
- You may hold 0 coins (100% cash/stablecoin) if the market regime looks bearish or no candidates
  have a clear edge, or up to 4 distinct coins from the candidate pool.
- Anti-churn hysteresis: retain an incumbent unless it has a severe risk_flag or a challenger beats
  its prob_beat_btc_14d by at least +0.06 with equal or higher confidence.
- Return valid JSON matching the schema."""


def estimate_cost_usd(tokens_in: int, tokens_out: int, search_queries: int) -> float:
    return round(
        (tokens_in / 1_000_000.0) * PRICE_PER_1M_INPUT
        + (tokens_out / 1_000_000.0) * PRICE_PER_1M_OUTPUT
        + search_queries * PRICE_PER_SEARCH,
        6,
    )


def _extract_usage(response) -> tuple[int, int, int]:
    usage = getattr(response, "usage_metadata", None)
    t_in = int(getattr(usage, "prompt_token_count", 0) or 0)
    t_out = int(getattr(usage, "candidates_token_count", 0) or 0) + int(getattr(usage, "thoughts_token_count", 0) or 0)
    n_search = 0
    cands = getattr(response, "candidates", None) or []
    if cands:
        gm = getattr(cands[0], "grounding_metadata", None)
        if gm:
            queries = getattr(gm, "web_search_queries", None) or []
            n_search = len(queries)
    return t_in, t_out, n_search


def _parse_response(response, schema_cls):
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema_cls):
        return parsed
    raw = (response.text or "").strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return schema_cls.model_validate_json(raw.strip())


def _call_gemini(client: genai.Client, sys_inst: str, prompt: str, schema_cls, use_search: bool = False):
    cfg_kwargs = {
        "system_instruction": sys_inst,
        "response_mime_type": "application/json",
        "response_schema": schema_cls,
        "temperature": 0.2,
    }
    if use_search:
        cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    obj = _parse_response(resp, schema_cls)
    t_in, t_out, n_q = _extract_usage(resp)
    return obj, t_in, t_out, n_q


def run_llm_arms(
    run_date: str,
    latest_df: pd.DataFrame,
    btc_regime: dict,
    goose_slate: list[dict],
    prev_pure_holdings: list[str],
) -> dict:
    """
    Executes shared Gemini research once per unique candidate ticker (to keep API costs low),
    then runs:
      - Hybrid Arm (Goose Top-4 refined by Gemini)
      - Pure Gemini Arm (Goose-blind 0-to-4 coin portfolio)
    Returns target weights, rationales, risk flags, and exact Gemini spend telemetry.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    telemetry = {
        "model": GEMINI_MODEL,
        "tokens_in": 0,
        "tokens_out": 0,
        "search_queries": 0,
        "calls": 0,
        "cost_usd": 0.0,
        "status": "skipped_no_api_key",
    }
    if not api_key:
        return {
            "hybrid_targets": {},
            "hybrid_notes": "GEMINI_API_KEY not set; Hybrid arm skipped.",
            "pure_targets": {},
            "pure_notes": "GEMINI_API_KEY not set; Pure Gemini arm skipped.",
            "assessments": {},
            "telemetry": telemetry,
        }

    client = genai.Client(api_key=api_key)
    telemetry["status"] = "success"

    # Build Pure Gemini candidate pool (Goose-blind): incumbents + top liquid/momentum coins by 30d return & 20d USD volume
    liquid = latest_df.copy()
    liquid["vol_usd_20d"] = liquid["vol_usd_20d"].fillna(0.0)
    top_liq = liquid.nlargest(25, "vol_usd_20d")
    top_mom = top_liq.nlargest(8, "ret_30d_pct")["ticker"].tolist()
    pure_pool_tickers = list(dict.fromkeys(list(prev_pure_holdings) + top_mom))[:10]

    # Union of tickers to research once (Goose slate up to 8 + Pure pool up to 10)
    goose_research_tickers = [r["ticker"] for r in goose_slate[:8]]
    all_to_research = list(dict.fromkeys(goose_research_tickers + pure_pool_tickers))

    latest_lookup = latest_df.set_index("ticker").to_dict(orient="index")
    assessments: dict[str, dict] = {}

    for t in all_to_research:
        info = latest_lookup.get(t, {})
        fact_sheet = {
            "ticker": t,
            "price_usd": round(float(info.get("adj_close", 0.0)), 6),
            "ret_7d_pct": round(float(info["ret_7d_pct"]), 2) if pd.notna(info.get("ret_7d_pct")) else None,
            "ret_30d_pct": round(float(info["ret_30d_pct"]), 2) if pd.notna(info.get("ret_30d_pct")) else None,
            "z_ma_80d": round(float(info["z_ma"]), 2) if pd.notna(info.get("z_ma")) else None,
            "rel_vol": round(float(info["rel_vol"]), 2) if pd.notna(info.get("rel_vol")) else None,
        }
        prompt = (
            f"As-of date: {run_date}\n"
            f"Evaluate crypto asset {t} using Google Search and this objective Fact Sheet:\n"
            f"{json.dumps(fact_sheet, indent=2)}\n"
            f"Estimate prob_beat_btc_14d, fundamental_score, confidence, risk_flag, and rationale."
        )
        try:
            res, t_in, t_out, n_q = _call_gemini(client, RESEARCH_SYS, prompt, CoinAssessment, use_search=True)
            telemetry["tokens_in"] += t_in
            telemetry["tokens_out"] += t_out
            telemetry["search_queries"] += max(n_q, 1)
            telemetry["calls"] += 1
            assessments[t] = res.model_dump()
            time.sleep(0.2)
        except Exception as exc:
            print(f"[LLM WARN] Research failed for {t}: {exc}")
            telemetry["status"] = "partial"

    # --- Arm 3: Hybrid (Goose Top-4 refined by Gemini) ---
    hybrid_targets: dict[str, float] = {}
    hybrid_notes = "No Goose holds active (BTC gate or 0 signals); Hybrid in 100% cash."
    if goose_slate:
        enriched_slate = []
        for row in goose_slate[:8]:
            t = row["ticker"]
            a = assessments.get(t, {})
            enriched_slate.append({**row, **a})
        h_prompt = (
            f"As-of date: {run_date}\n"
            f"Goose active hold slate (sorted by gam_rank):\n"
            f"{json.dumps(enriched_slate, indent=2)}\n"
            f"Select up to 4 tickers for the Hybrid portfolio."
        )
        try:
            h_dec, t_in, t_out, n_q = _call_gemini(client, HYBRID_SYS, h_prompt, HybridSelection, use_search=False)
            telemetry["tokens_in"] += t_in
            telemetry["tokens_out"] += t_out
            telemetry["search_queries"] += n_q
            telemetry["calls"] += 1
            valid_set = {r["ticker"] for r in goose_slate[:8]}
            chosen = [t for t in dict.fromkeys(h_dec.selected_tickers) if t in valid_set][:PORTFOLIO_SIZE]
            if chosen:
                exp = min(1.0, len(chosen) / float(PORTFOLIO_SIZE))
                w = exp / len(chosen)
                hybrid_targets = {t: round(w, 6) for t in chosen}
            hybrid_notes = h_dec.notes
        except Exception as exc:
            print(f"[LLM WARN] Hybrid selection failed; falling back to Goose Top-4: {exc}")
            fallback = [r["ticker"] for r in goose_slate[:PORTFOLIO_SIZE]]
            exp = min(1.0, len(fallback) / float(PORTFOLIO_SIZE))
            hybrid_targets = {t: round(exp / len(fallback), 6) for t in fallback} if fallback else {}
            hybrid_notes = f"Fallback to Goose Top-4 ({exc})"
            telemetry["status"] = "partial"

    # --- Arm 2: Pure Gemini (Goose-blind) ---
    pure_targets: dict[str, float] = {}
    pure_notes = "No candidates evaluated."
    pure_slate = []
    for t in pure_pool_tickers:
        if t in assessments:
            info = latest_lookup.get(t, {})
            pure_slate.append({
                "ticker": t,
                "is_incumbent": t in prev_pure_holdings,
                "price_usd": round(float(info.get("adj_close", 0.0)), 6),
                "ret_7d_pct": round(float(info["ret_7d_pct"]), 2) if pd.notna(info.get("ret_7d_pct")) else None,
                "ret_30d_pct": round(float(info["ret_30d_pct"]), 2) if pd.notna(info.get("ret_30d_pct")) else None,
                **assessments[t],
            })

    if pure_slate:
        p_prompt = (
            f"As-of date: {run_date}\n"
            f"BTC Macro Context: {json.dumps(btc_regime)}\n"
            f"Current Incumbent Holdings: {prev_pure_holdings}\n"
            f"Researched Candidate Pool ({len(pure_slate)} coins):\n"
            f"{json.dumps(pure_slate, indent=2)}\n"
            f"Select 0 to 4 coins for the Pure Gemini portfolio."
        )
        try:
            p_dec, t_in, t_out, n_q = _call_gemini(client, PURE_GEMINI_SYS, p_prompt, PureGeminiSelection, use_search=False)
            telemetry["tokens_in"] += t_in
            telemetry["tokens_out"] += t_out
            telemetry["search_queries"] += n_q
            telemetry["calls"] += 1
            valid_pure = {r["ticker"] for r in pure_slate}
            chosen_p = [t for t in dict.fromkeys(p_dec.selected_tickers) if t in valid_pure][:PORTFOLIO_SIZE]
            if chosen_p:
                exp = min(1.0, len(chosen_p) / float(PORTFOLIO_SIZE))
                w = exp / len(chosen_p)
                pure_targets = {t: round(w, 6) for t in chosen_p}
            pure_notes = p_dec.notes
        except Exception as exc:
            print(f"[LLM WARN] Pure Gemini selection failed: {exc}")
            pure_notes = f"Selection error ({exc}); holding cash."
            telemetry["status"] = "partial"

    telemetry["cost_usd"] = estimate_cost_usd(
        telemetry["tokens_in"], telemetry["tokens_out"], telemetry["search_queries"]
    )
    return {
        "hybrid_targets": hybrid_targets,
        "hybrid_notes": hybrid_notes,
        "pure_targets": pure_targets,
        "pure_notes": pure_notes,
        "assessments": assessments,
        "telemetry": telemetry,
    }
