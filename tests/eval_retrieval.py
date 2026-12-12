"""Benchmark Dense vs. Hybrid (bge-small + BM25) Qdrant retrieval on 50 cases."""

import math
import sys
import time
from pathlib import Path

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant.config import COLLECTION_NAME, EMBEDDING_MODEL, QDRANT_PATH, SPARSE_MODEL

# (query, expected_pdf, expected_keywords) — 50 grounded questions across 4 PDFs
CASES = [
    # payments.pdf (13)
    ("What is the standard UPI daily transaction limit?", "payments.pdf", ["1,00,000"]),
    ("What is the UPI special category limit for tax and hospital payments?", "payments.pdf", ["5,00,000"]),
    ("What is the UPI Lite per-transaction and wallet limit?", "payments.pdf", ["500", "2,000"]),
    ("What is the minimum and maximum IMPS transaction limit?", "payments.pdf", ["1", "5,00,000"]),
    ("Is IMPS available on Sundays and public holidays?", "payments.pdf", ["24x7x365", "sundays"]),
    ("What are the typical IMPS charges at some banks?", "payments.pdf", ["2", "15", "gst"]),
    ("Since when does NEFT operate 24x7x365?", "payments.pdf", ["2019", "december"]),
    ("What are branch-assisted NEFT charges?", "payments.pdf", ["2.50", "25", "gst"]),
    ("What happens to NEFT transactions above Rs. 25,00,000 after 6:30 PM?", "payments.pdf", ["25,00,000", "18:30"]),
    ("When did RTGS become available 24x7x365?", "payments.pdf", ["2020", "december"]),
    ("What is the minimum RTGS transaction amount?", "payments.pdf", ["2,00,000"]),
    ("What cash deposit amount in a year triggers Form 26AS reporting?", "payments.pdf", ["10,00,000"]),
    ("When is PAN mandatory for cash deposits at a bank branch?", "payments.pdf", ["50,000"]),
    # loans_cards.pdf (13)
    ("When did RBI ban foreclosure penalties on floating-rate home loans?", "loans_cards.pdf", ["2012", "june"]),
    ("When did zero prepayment charges take effect under RBI 2025 Directions?", "loans_cards.pdf", ["january 1, 2026"]),
    ("Which institutions cannot charge prepayment fees on floating-rate individual loans?", "loans_cards.pdf", ["nbfc", "sfb", "ucb"]),
    ("What is the minimum CIBIL score for prime lowest interest rates?", "loans_cards.pdf", ["750"]),
    ("What risk spread applies to CIBIL scores between 650 and 749?", "loans_cards.pdf", ["0.50%", "1.50%"]),
    ("What is the home loan LTV cap for loans up to Rs. 30 lakh?", "loans_cards.pdf", ["90%"]),
    ("What is the typical home loan processing fee?", "loans_cards.pdf", ["0.25%", "0.50%"]),
    ("What is the EMI bounce or cheque dishonour charge?", "loans_cards.pdf", ["500", "750"]),
    ("How long is the credit card interest-free grace period?", "loans_cards.pdf", ["45", "50"]),
    ("What annual interest rate applies if you only pay the 5% minimum due?", "loans_cards.pdf", ["36%", "45%"]),
    ("What is the RBI credit card grace window after the due date?", "loans_cards.pdf", ["3-day"]),
    ("What is the foreign currency markup fee on credit cards?", "loans_cards.pdf", ["2.0%", "3.5%", "18%"]),
    ("What is the credit card cash advance fee?", "loans_cards.pdf", ["2.5%", "500"]),
    # fraud_rules.pdf (12)
    ("What is customer liability if fraud is caused by bank negligence?", "fraud_rules.pdf", ["zero"]),
    ("What is the reporting window for zero liability in third-party breach?", "fraud_rules.pdf", ["3 working days"]),
    ("How are working days counted for fraud reporting?", "fraud_rules.pdf", ["home branch"]),
    ("When does limited liability apply for unauthorized transactions?", "fraud_rules.pdf", ["4", "7"]),
    ("What is the maximum fraud liability cap for BSBD accounts?", "fraud_rules.pdf", ["5,000"]),
    ("What happens to fraud losses occurring after the customer reports?", "fraud_rules.pdf", ["bank"]),
    ("Who bears the loss if the customer shares OTP, PIN, or CVV?", "fraud_rules.pdf", ["customer"]),
    ("Who carries the burden of proof in disputed unauthorized transactions?", "fraud_rules.pdf", ["bank"]),
    ("What is the card chargeback dispute reporting deadline?", "fraud_rules.pdf", ["60 days"]),
    ("What is the shadow reversal timeline after reporting fraud?", "fraud_rules.pdf", ["10"]),
    ("What is the National Cyber Crime Helpline number?", "fraud_rules.pdf", ["1930"]),
    ("What website should be used to report cyber crime in the golden hour?", "fraud_rules.pdf", ["cybercrime.gov.in"]),
    # fd_tax.pdf (12)
    ("What is the general citizen FD TDS threshold per financial year?", "fd_tax.pdf", ["50,000"]),
    ("What is the senior citizen FD TDS threshold per financial year?", "fd_tax.pdf", ["1,00,000"]),
    ("What TDS rate applies if PAN is not linked to the bank account?", "fd_tax.pdf", ["20%"]),
    ("Who can submit Form 15G to avoid FD TDS deduction?", "fd_tax.pdf", ["below 60"]),
    ("Who can submit Form 15H to prevent FD TDS deduction?", "fd_tax.pdf", ["senior", "15h"]),
    ("Is FD interest tax-free when TDS is exempt?", "fd_tax.pdf", ["not", "tax-free"]),
    ("Is premature withdrawal allowed on a 5-year Tax-Saving FD?", "fd_tax.pdf", ["not permitted"]),
    ("Which FD tenure qualifies for Section 80C tax deduction?", "fd_tax.pdf", ["5-year", "80c"]),
    ("What is the Standard Deduction under the New vs Old Tax Regime?", "fd_tax.pdf", ["75,000", "50,000"]),
    ("What is the maximum Section 80C deduction limit?", "fd_tax.pdf", ["1,50,000"]),
    ("What is the extra NPS deduction under Section 80CCD(1B)?", "fd_tax.pdf", ["50,000"]),
    ("What is the Section 80D health insurance deduction for self and family?", "fd_tax.pdf", ["25,000"]),
]


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[max(0, math.ceil((p / 100) * len(s)) - 1)]


def run(mode: RetrievalMode, dense_emb, sparse_emb) -> None:
    kwargs = {"embedding": dense_emb, "path": str(QDRANT_PATH), "collection_name": COLLECTION_NAME, "retrieval_mode": mode}
    if mode == RetrievalMode.HYBRID:
        kwargs["sparse_embedding"] = sparse_emb

    vs = QdrantVectorStore.from_existing_collection(**kwargs)
    vs.similarity_search("UPI limit", k=3)  # warm up

    hits, recalls, times, misses = 0, [], [], []
    for query, pdf, terms in CASES:
        t0 = time.perf_counter()
        docs = vs.similarity_search(query, k=3)
        times.append((time.perf_counter() - t0) * 1000)

        src_ok = pdf in [Path(d.metadata.get("source", "")).name for d in docs]
        if src_ok:
            hits += 1
        text = " ".join(d.page_content.lower() for d in docs)
        score = sum(1 for t in terms if t.lower() in text) / len(terms)
        recalls.append(score)
        if not src_ok or score < 1.0:
            misses.append((query, pdf, [t for t in terms if t.lower() not in text]))

    vs.client.close()
    print(
        f"{mode.name:<6} | Hit@3: {hits / len(CASES) * 100:5.1f}% ({hits}/{len(CASES)}) "
        f"| Keyword Recall@3: {sum(recalls) / len(recalls) * 100:5.1f}% "
        f"| p50: {pct(times, 50):5.1f} ms | p95: {pct(times, 95):5.1f} ms"
    )
    for q, pdf, missing in misses:
        print(f"   MISS [{pdf}] missing={missing} | {q}")


if __name__ == "__main__":
    dense = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    sparse = FastEmbedSparse(model_name=SPARSE_MODEL)
    print(f"=== Qdrant Retrieval Benchmark (n={len(CASES)}) ===")
    run(RetrievalMode.DENSE, dense, sparse)
    run(RetrievalMode.HYBRID, dense, sparse)
