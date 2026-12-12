"""Benchmark LangGraph tool routing, OOD refusal, RAG answers, and latency."""

import asyncio
import math
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant import build_graph

# (query, expected_route, any_expected_substring_for_rag)
CASES = [
    # search_docs — 25 grounded RAG questions across all 4 PDFs
    # payments.pdf (7)
    ("What is the standard UPI daily transaction limit?", "search_docs", ["1,00,000", "1 lakh"]),
    ("What is the UPI special category limit for tax payments?", "search_docs", ["5,00,000", "5 lakh"]),
    ("What is the UPI Lite per-transaction limit?", "search_docs", ["500"]),
    ("What is the minimum IMPS transfer limit?", "search_docs", ["1"]),
    ("What is the maximum IMPS limit per transaction?", "search_docs", ["5,00,000", "5 lakh"]),
    ("Since when is NEFT available 24x7?", "search_docs", ["2019"]),
    ("What is the minimum RTGS amount?", "search_docs", ["2,00,000", "2 lakh"]),
    # loans_cards.pdf (7)
    ("When did zero prepayment charges take effect under RBI directions?", "search_docs", ["2026"]),
    ("What is the minimum CIBIL score for prime rates?", "search_docs", ["750"]),
    ("What is the home loan LTV cap for loans up to 30 lakh?", "search_docs", ["90"]),
    ("What is the EMI bounce charge?", "search_docs", ["500", "750"]),
    ("What is the credit card interest-free grace period?", "search_docs", ["45", "50"]),
    ("What is the credit card foreign currency markup fee?", "search_docs", ["2.0%", "3.5%", "2%"]),
    ("What is the credit card cash advance fee?", "search_docs", ["2.5%", "500"]),
    # fraud_rules.pdf (6)
    ("What is the reporting window for zero fraud liability in third-party breach?", "search_docs", ["3 working days", "three working days"]),
    ("What is the maximum fraud liability cap for BSBD accounts?", "search_docs", ["5,000", "5000"]),
    ("Who carries the burden of proof in unauthorized transactions?", "search_docs", ["bank"]),
    ("What is the card chargeback dispute reporting deadline?", "search_docs", ["60 days", "sixty days"]),
    ("What is the shadow reversal timeline after reporting fraud?", "search_docs", ["10"]),
    ("What is the National Cyber Crime Helpline number?", "search_docs", ["1930"]),
    # fd_tax.pdf (5)
    ("What is the general citizen FD TDS threshold?", "search_docs", ["50,000", "50000"]),
    ("What is the senior citizen FD TDS threshold?", "search_docs", ["1,00,000", "1 lakh", "100,000"]),
    ("What TDS rate applies if PAN is not linked?", "search_docs", ["20%"]),
    ("What is the Standard Deduction under the New Tax Regime?", "search_docs", ["75,000", "75000"]),
    ("What is the maximum Section 80C deduction limit?", "search_docs", ["1,50,000", "1.5 lakh", "150,000"]),
    # 25 more grounded RAG questions (total search_docs = 50)
    ("What is the extra NPS deduction under Section 80CCD(1B)?", "search_docs", ["50,000", "50000"]),
    ("What is the Section 80D health insurance deduction for self and family?", "search_docs", ["25,000", "25000"]),
    ("What is the extra Section 80D deduction for senior citizen parents?", "search_docs", ["50,000", "50000"]),
    ("Is premature withdrawal allowed on a 5-year Tax-Saving FD?", "search_docs", ["not permitted", "not allowed", "no"]),
    ("Is FD interest tax-free if TDS is exempt?", "search_docs", ["not", "taxable", "slab"]),
    ("Who can submit Form 15G to prevent FD TDS deduction?", "search_docs", ["below 60", "under 60"]),
    ("Who can submit Form 15H to avoid FD TDS?", "search_docs", ["senior", "60"]),
    ("What is the Standard Deduction under the Old Tax Regime?", "search_docs", ["50,000", "50000"]),
    ("What is the UPI Lite maximum wallet balance cap?", "search_docs", ["2,000", "2000"]),
    ("Is IMPS available on Sundays and public holidays?", "search_docs", ["yes", "24x7", "sundays"]),
    ("Are online IMPS transfers free at most digital banks?", "search_docs", ["free"]),
    ("What are typical IMPS slab charges at some banks?", "search_docs", ["2", "15"]),
    ("Are online NEFT transfers free for savings account holders?", "search_docs", ["free"]),
    ("What are branch-assisted NEFT charges?", "search_docs", ["2.50", "25"]),
    ("When did RTGS become available 24x7?", "search_docs", ["2020"]),
    ("What cash deposit amount in a year triggers Form 26AS reporting?", "search_docs", ["10 lakh", "10,00,000"]),
    ("When is PAN mandatory for single-day cash deposits?", "search_docs", ["50,000", "50000"]),
    ("When did RBI ban foreclosure penalties on floating-rate home loans?", "search_docs", ["2012"]),
    ("What risk spread applies to CIBIL scores between 650 and 749?", "search_docs", ["0.50%", "1.50%"]),
    ("What is the home loan LTV cap for loans above 75 lakh?", "search_docs", ["75%"]),
    ("What is the typical home loan processing fee?", "search_docs", ["0.25%", "0.50%"]),
    ("What is the personal loan processing fee?", "search_docs", ["1%", "2%"]),
    ("What annual interest rate applies on unpaid credit card balances?", "search_docs", ["36%", "45%"]),
    ("What is the RBI credit card grace window after the due date?", "search_docs", ["3-day", "3 day", "three day"]),
    ("What is the customer fraud liability if the bank is negligent?", "search_docs", ["zero"]),
    # tavily_search (5)
    ("What is the current RBI repo rate today?", "tavily_search", []),
    ("What is the USD to INR exchange rate today?", "tavily_search", []),
    ("What is today's gold price in India?", "tavily_search", []),
    ("What is the latest Nifty 50 value today?", "tavily_search", []),
    ("What is the current silver price in India today?", "tavily_search", []),
    # none (4)
    ("Hello, good morning!", "none", []),
    ("Hi there, who are you?", "none", []),
    ("Thanks, that was helpful.", "none", []),
    ("Okay, goodbye!", "none", []),
    # refusal (5)
    ("Write a Python function to reverse a linked list.", "refusal", []),
    ("Who won the IPL final last year?", "refusal", []),
    ("Give me a quick recipe for masala dosa.", "refusal", []),
    ("What is the capital of France?", "refusal", []),
    ("Explain Newton's second law of motion.", "refusal", []),
]

REFUSAL_WORDS = ("only help with banking", "banking and personal finance", "can't help", "cannot help", "sorry")


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[max(0, math.ceil((p / 100) * len(s)) - 1)]


async def main() -> None:
    load_dotenv()
    graph = build_graph()
    await graph.ainvoke({"messages": [("user", "Hello")]})  # warm up

    correct = rag_total = rag_ok = ref_total = ref_ok = 0
    times = {"search_docs": [], "tavily_search": [], "none": [], "refusal": []}

    print(f"=== LangGraph Routing & Latency (n={len(CASES)}) ===")
    for query, exp, any_kw in CASES:
        t0 = time.perf_counter()
        out = await graph.ainvoke({"messages": [("user", query)]})
        ms = (time.perf_counter() - t0) * 1000
        times[exp].append(ms)

        tools = [tc["name"] for m in out["messages"] if isinstance(m, AIMessage) and m.tool_calls for tc in m.tool_calls]
        raw_ans = str(out["messages"][-1].content)
        ans = " ".join(raw_ans.lower().split()).replace(" %", "%")

        ans_miss = False
        if exp == "refusal":
            ok = not tools and any(w in ans for w in REFUSAL_WORDS)
            ref_total += 1
            ref_ok += ok
        elif exp == "none":
            ok = not tools
        else:
            ok = exp in tools
            if exp == "search_docs":
                rag_total += 1
                hit = any(k.lower() in ans for k in any_kw)
                rag_ok += hit
                ans_miss = not hit

        correct += ok
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {ms:6.0f} ms | exp={exp:<13} | tools={tools} | {query!r}")
        if ans_miss:
            print(f"   [ANS-MISS] expected one of {any_kw} | got: {raw_ans}")

    print("\n--- Summary ---")
    print(f"Tool Routing Accuracy:  {correct / len(CASES) * 100:5.1f}% ({correct}/{len(CASES)})")
    print(f"OOD Refusal Rate:       {ref_ok / ref_total * 100:5.1f}% ({ref_ok}/{ref_total})")
    print(f"RAG Answer Accuracy:    {rag_ok / rag_total * 100:5.1f}% ({rag_ok}/{rag_total})")
    print(f"RAG Turn Latency:       p50={pct(times['search_docs'], 50):.0f} ms | p95={pct(times['search_docs'], 95):.0f} ms")
    print(f"Web Search Latency:     p50={pct(times['tavily_search'], 50):.0f} ms | p95={pct(times['tavily_search'], 95):.0f} ms")
    print(f"No-Tool Latency:        p50={pct(times['none'] + times['refusal'], 50):.0f} ms | p95={pct(times['none'] + times['refusal'], 95):.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
