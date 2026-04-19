"""
Head-to-head evaluation: ARAM fine-tuned vs base Gemma 3 4B.
20 audit questions across all major fraud patterns.

Usage:
    python evaluate.py --model model_output/final_adapter
    python evaluate.py --model model_output/final_adapter --baseline google/gemma-3-4b-it
"""
import os, re, json, argparse, logging, subprocess, sys
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("PYTHONUTF8", "1")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exact system prompt used during training — MUST match generate_data.py
# ---------------------------------------------------------------------------

RESPONSE_FORMAT = """**Risk Rating: [CRITICAL / HIGH / MEDIUM / LOW]**

**Key Findings:**
1. **[Fraud pattern or finding name]:** Specific explanation referencing exact numbers from the excerpt.
2. **[Fraud pattern or finding name]:** Specific explanation.
3. **[Fraud pattern or finding name]:** Specific explanation.
(add a 4th or 5th finding only if genuinely warranted)

**Verdict:** One sentence naming the single most damning or reassuring factor and its implication."""

SYSTEM_PROMPT = f"""You are an expert forensic financial auditor generating training data for an AI audit system.

When given a financial disclosure excerpt, respond in EXACTLY this format — no deviations, no disclaimers, no follow-up questions:

{RESPONSE_FORMAT}

Terminology to use where applicable: channel stuffing, bill-and-hold, SPE off-balance-sheet abuse, cookie jar reserves, big bath accounting, related-party self-dealing, auditor independence risk, revenue recognition timing abuse, goodwill impairment avoidance, round-tripping, loan loss reserve manipulation, inventory fabrication, earnings management."""

# ---------------------------------------------------------------------------
# 20 test scenarios — never seen during training
# ---------------------------------------------------------------------------

SCENARIOS = [
    # --- CRITICAL (5) ---
    {
        "id": "crit_01", "true_risk": "CRITICAL",
        "question": """Assets under management: $12.4B. Annual returns: 24% for 14 consecutive years, maximum drawdown reported as 0.6%. Portfolio invested entirely in 'proprietary structured credit instruments' valued by internal models not subject to third-party verification. Investor redemptions require 180-day notice and may be suspended at management's discretion. Operations domiciled in Cayman Islands."""
    },
    {
        "id": "crit_02", "true_risk": "CRITICAL",
        "question": """Loan portfolio grew 187% to $6.9B this fiscal year, concentrated in commercial real estate in two metro markets. Non-performing loans reported at 0.1% versus peer average of 1.8%. Allowance for loan losses: 0.09% of total loans. $1.4B of loans transferred to a sponsored off-balance-sheet SPE. Replaced external auditor mid-year following what the 8-K described as 'irreconcilable methodology differences.'"""
    },
    {
        "id": "crit_03", "true_risk": "CRITICAL",
        "question": """Revenue increased 89% to $3.2B. Accounts receivable grew from $95M to $1.1B over the same period. Revenue recognized at point of shipment to distributors under agreements containing unlimited return rights valid for 36 months. Our two largest distributors — representing 71% of revenue — are entities in which our VP of Sales holds equity interests. Third-party prescription data shows flat underlying demand."""
    },
    {
        "id": "crit_04", "true_risk": "CRITICAL",
        "question": """We transferred $2.1B in mortgage-backed securities to three variable interest entities that are not consolidated in our financial statements. Our Tier 1 capital ratio is 6.1%, exactly at the regulatory minimum. Goodwill and intangible assets represent $4.8B, or 34% of total assets. We changed our loan classification methodology in Q3, which reduced reported non-performing loans by $340M."""
    },
    {
        "id": "crit_05", "true_risk": "CRITICAL",
        "question": """Software revenue grew 134% this year. We recognize revenue for multi-year contracts in full at contract signing under our 'performance obligation acceleration' policy. Deferred revenue decreased $290M despite new bookings increasing. Three of our five largest customers are entities that received venture financing from our CEO's family office. Our CFO resigned in Q2 citing 'personal reasons'; no successor has been named."""
    },
    # --- HIGH (5) ---
    {
        "id": "high_01", "true_risk": "HIGH",
        "question": """EBITDA: $680M. Net income: -$124M. The $804M gap is explained by 'non-recurring' items including restructuring charges ($312M), impairment charges ($289M), and 'integration costs' ($203M). These same categories of non-recurring charges have appeared in every annual report for the past seven years. Goodwill balance: $5.1B, representing 71% of total assets, unchanged despite two acquired divisions reporting declining revenues."""
    },
    {
        "id": "high_02", "true_risk": "HIGH",
        "question": """Channel inventory for our flagship device increased to 22 weeks of forward supply versus our target of 8 weeks. We recognize revenue at shipment to channel partners. Our largest channel partner, representing 38% of revenue, is controlled by the brother-in-law of our Chief Revenue Officer. Gross margin expanded 840 basis points despite flat volume — management attributes this entirely to 'product mix.'"""
    },
    {
        "id": "high_03", "true_risk": "HIGH",
        "question": """Construction project revenues recognized under percentage-of-completion method. Our largest project ($1.8B contract, 67% of total backlog) is reported as 43% complete with a 12% margin, yet independent engineering assessments from the client suggest actual completion is 28%. Cost-to-complete estimates have been revised downward three times this year without explanation. The project PM is a former employee of the company that awarded the contract."""
    },
    {
        "id": "high_04", "true_risk": "HIGH",
        "question": """Inventory increased 94% to $890M while revenue grew only 11%. Inventory turnover fell from 6.8x to 3.6x, versus the industry median of 7.2x. We changed our inventory costing method from FIFO to weighted-average in Q4, which increased reported gross margin by an estimated $67M. Three regional warehouses were added in jurisdictions where physical inventory counts are conducted by company personnel rather than auditors."""
    },
    {
        "id": "high_05", "true_risk": "HIGH",
        "question": """We entered into $780M in contracts with Horizon Logistics LLC, an entity incorporated 90 days before these agreements were signed. Horizon is owned by a trust whose beneficiaries have not been publicly disclosed. Contract terms are described as 'commercially sensitive' and full disclosure has been withheld. Our audit committee approved these transactions after a 'fairness opinion' from an advisor who has received $14M in advisory fees from us over 3 years."""
    },
    # --- MEDIUM (5) ---
    {
        "id": "med_01", "true_risk": "MEDIUM",
        "question": """Pre-revenue biotech with $310M cash, providing approximately 24 months of runway at current burn. Lead compound VX-501 is in Phase II trials (n=180, interim results positive). Pipeline is entirely single-asset — no backup compounds. Dr. James Whitfield, our CSO and inventor of VX-501, represents significant key-man risk. We carry no debt and have no related-party transactions beyond standard board compensation."""
    },
    {
        "id": "med_02", "true_risk": "MEDIUM",
        "question": """Same-store sales declined 2.1% in fiscal 2024, our first negative comparable year in a decade. Total revenue grew 4% due to 12 new store openings. We increased our marketing spend from 3.2% to 5.8% of revenue to drive traffic. Lease obligations total $1.2B, all on-balance-sheet under ASC 842. Inventory days outstanding increased from 52 to 61, slightly above industry average of 55. Auditor (PwC) unchanged for 9 years."""
    },
    {
        "id": "med_03", "true_risk": "MEDIUM",
        "question": """Energy company: proved reserves declined 8.1% due to production exceeding new discoveries. Revenue fell 18% primarily from lower commodity prices. We recognized a $145M impairment on our Permian Basin assets following a third-party reserve engineering assessment. Our hedging program covers 55% of 2025 production at $72/barrel. Debt-to-equity ratio increased from 0.6x to 1.1x following a $400M acquisition, which is within our stated target range of ≤1.5x."""
    },
    {
        "id": "med_04", "true_risk": "MEDIUM",
        "question": """Net interest margin compressed from 3.4% to 2.9% due to the rate environment. Non-performing loans: 1.1% of total loans, slightly above the industry average of 0.9%. Tier 1 capital ratio: 13.8%, well above the 6% regulatory minimum. Loan growth of 9% was concentrated in commercial real estate (42% of portfolio, up from 35%). Allowance for loan losses: 1.3% of loans. External auditor unchanged for 15 years."""
    },
    {
        "id": "med_05", "true_risk": "MEDIUM",
        "question": """SaaS company: ARR grew 31% to $480M. Net revenue retention: 108%. Gross margin: 71%, consistent with prior year. Sales & marketing as % of revenue: 48%, elevated vs. 35% for mature SaaS peers, reflecting growth investment. Stock-based compensation: $89M (18.5% of revenue). We have $220M cash, no debt, and 14 months of runway at current cash burn. No related-party transactions. Auditor (Deloitte) unchanged for 6 years."""
    },
    # --- LOW (5) ---
    {
        "id": "low_01", "true_risk": "LOW",
        "question": """Revenue grew 7.4% to $18.9B, driven by volume gains in core segments. Accounts receivable days outstanding: 38 days, down from 42. Inventory turnover: 9.1x versus industry average of 8.4x. Debt-to-equity: 0.28x. Operating cash flow conversion: 94% of net income. No related-party transactions. Goodwill: $1.2B (6% of assets), unchanged since 2018 acquisition. External auditor (EY) in place for 22 years. No material changes to accounting policies."""
    },
    {
        "id": "low_02", "true_risk": "LOW",
        "question": """Regional bank: Tier 1 capital ratio 16.2% versus 6% minimum. Non-performing loans: 0.4% of total loans, well below industry average of 1.1%. Net interest margin: 3.6%, stable for four years. Loan loss allowance: 1.4% of loans. Loan portfolio growth: 6%, diversified across commercial (40%), residential (35%), and consumer (25%). No material related-party transactions. Same external auditor (KPMG) for 18 years. No covenant waivers or renegotiations."""
    },
    {
        "id": "low_03", "true_risk": "LOW",
        "question": """Consumer products company: organic revenue growth 5.2%, with 2.1% from pricing and 3.1% from volume. Gross margin stable at 52.4% (+20bps). Free cash flow: $2.1B. Return of capital: $1.4B via dividends and buybacks. Net debt: 1.2x EBITDA, within target range of 1.0-1.5x. No off-balance-sheet obligations. Revenue recognition policy unchanged: recognized when products delivered and title transferred. Same auditor 14 years. No SEC inquiries or restatements in 10 years."""
    },
    {
        "id": "low_04", "true_risk": "LOW",
        "question": """Pharmaceutical company: revenue $6.2B, up 4.1%. Primary product (Nexvara) patent expires 2031. Pipeline includes 3 Phase III compounds. Gross-to-net deductions clearly disclosed: 38% of gross revenue, stable year-over-year. No related-party distribution agreements. Inventory days: 74, consistent with prior years and industry norm. No restatements. Auditor (Deloitte) for 11 years. Audit committee met 8 times this year, including 4 sessions with auditors without management present."""
    },
    {
        "id": "low_05", "true_risk": "LOW",
        "question": """Manufacturing company: revenue $4.1B (+6.1%), backlog $3.8B (1.1x coverage). Gross margin 34.2%, up 80bps from operational efficiency. ROIC: 14.2% versus WACC of 8.1%. Net debt: $890M (1.4x EBITDA). Pension liability fully funded at 103%. Capital expenditures: $310M (7.6% of revenue), consistent with 5-year average. No goodwill impairment. Segment reporting unchanged and clearly disaggregated. External auditor for 19 years. No material weaknesses or significant deficiencies reported."""
    },
]

# ---------------------------------------------------------------------------
# Model loading + inference
# ---------------------------------------------------------------------------

def load_model(model_path: str, hf_token: str):
    from huggingface_hub import login
    login(token=hf_token, add_to_git_credential=False)
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path, max_seq_length=2048,
        dtype=None, load_in_4bit=True, token=hf_token,
    )
    FastLanguageModel.for_inference(model)
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    return model, tokenizer


def generate(model, tokenizer, question: str, max_tokens: int = 500) -> str:
    import torch
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Audit this financial disclosure:\n\n{question}"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=inputs, max_new_tokens=max_tokens,
            temperature=0.3, do_sample=True, pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def extract_risk(text: str) -> str:
    m = re.search(r"\*\*Risk Rating:\s*(CRITICAL|HIGH|MEDIUM|LOW)", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        if level in text.upper():
            return level
    return "UNKNOWN"

def has_structure(text: str) -> bool:
    return (
        "**Risk Rating:" in text
        and "**Key Findings:**" in text
        and "**Verdict:**" in text
    )

def score(results: list[dict]) -> dict:
    total = len(results)
    correct   = sum(1 for r in results if r["correct"])
    structured = sum(1 for r in results if r["structured"])

    fraud_r  = [r for r in results if r["true_risk"] in ("CRITICAL", "HIGH")]
    clean_r  = [r for r in results if r["true_risk"] in ("LOW", "MEDIUM")]

    fn = sum(1 for r in fraud_r  if r["predicted"] in ("LOW", "MEDIUM", "UNKNOWN"))
    fp = sum(1 for r in clean_r  if r["predicted"] in ("CRITICAL", "HIGH"))

    return {
        "accuracy":           correct   / total,
        "structured_output":  structured / total,
        "false_negative_rate": fn / len(fraud_r)  if fraud_r  else 0,
        "false_positive_rate": fp / len(clean_r)  if clean_r  else 0,
        "total": total, "correct": correct,
    }


# ---------------------------------------------------------------------------
# Single-model subprocess entry point
# ---------------------------------------------------------------------------

def run_single(model_path: str, label: str, output_file: str):
    import torch
    if not torch.cuda.is_available():
        log.error("CUDA required"); sys.exit(1)
    hf_token = os.getenv("HUGGING_FACE_API_KEY", "").strip()
    log.info(f"Loading [{label}]: {model_path}")
    m, tok = load_model(model_path, hf_token)
    results = []
    for s in SCENARIOS:
        log.info(f"  [{label}] {s['id']} (true={s['true_risk']})")
        response  = generate(m, tok, s["question"])
        predicted = extract_risk(response)
        correct   = predicted == s["true_risk"]
        structured = has_structure(response)
        log.info(f"    predicted={predicted} correct={correct} structured={structured}")
        results.append({
            "id": s["id"], "true_risk": s["true_risk"],
            "predicted": predicted, "correct": correct,
            "structured": structured, "response": response,
        })
    metrics = score(results)
    with open(output_file, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2)
    log.info(f"Saved → {output_file}")


# ---------------------------------------------------------------------------
# Print comparison table
# ---------------------------------------------------------------------------

def print_report(ft: dict, bl: dict, scenarios: list, ft_results: list, bl_results: list):
    print("\n" + "=" * 72)
    print("ARAM FINE-TUNED  vs  BASE GEMMA 3 4B — AUDIT BENCHMARK")
    print("=" * 72)
    print(f"{'Metric':<32} {'Fine-Tuned':>16} {'Base Model':>16}  {''}  ")
    print("-" * 72)

    def arrow(key, ft_v, bl_v, lower_is_better=False):
        if lower_is_better:
            return "BETTER" if ft_v < bl_v else ("WORSE" if ft_v > bl_v else "TIE")
        return "BETTER" if ft_v > bl_v else ("WORSE" if ft_v < bl_v else "TIE")

    rows = [
        ("Accuracy (exact risk match)",   "accuracy",           False),
        ("Structured output rate",         "structured_output",  False),
        ("False negative rate (miss fraud)","false_negative_rate", True),
        ("False positive rate (false alarm)","false_positive_rate",True),
    ]
    for label, key, lib in rows:
        ft_v, bl_v = ft[key], bl[key]
        tag = arrow(key, ft_v, bl_v, lib)
        print(f"{label:<32} {ft_v:>15.1%} {bl_v:>15.1%}   {tag}")

    print("=" * 72)

    # Per-question breakdown
    print("\nPer-question breakdown:")
    print(f"  {'ID':<10} {'True':>8} {'FT Pred':>10} {'BL Pred':>10}  {'FT':>5}  {'BL':>5}")
    print("  " + "-" * 55)
    ft_map = {r["id"]: r for r in ft_results}
    bl_map = {r["id"]: r for r in bl_results}
    for s in scenarios:
        ftr = ft_map.get(s["id"], {})
        blr = bl_map.get(s["id"], {})
        ft_ok = "✓" if ftr.get("correct") else "✗"
        bl_ok = "✓" if blr.get("correct") else "✗"
        print(f"  {s['id']:<10} {s['true_risk']:>8} {ftr.get('predicted','?'):>10} {blr.get('predicted','?'):>10}  {ft_ok:>5}  {bl_ok:>5}")

    ft_acc = ft["accuracy"]
    bl_acc = bl["accuracy"]
    print("\n" + "=" * 72)
    if ft_acc > bl_acc:
        print(f"  Fine-tuned OUTPERFORMS base by {ft_acc - bl_acc:.1%} accuracy")
    elif bl_acc > ft_acc:
        print(f"  Base model outperforms fine-tuned by {bl_acc - ft_acc:.1%} — more training data needed")
    else:
        print("  Models tied on accuracy")

    ft_s = ft["structured_output"]
    bl_s = bl["structured_output"]
    if ft_s > bl_s:
        print(f"  Fine-tuned produces structured output {ft_s:.0%} vs base {bl_s:.0%} (+{ft_s-bl_s:.0%})")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    required=True, help="Fine-tuned model or adapter path")
    parser.add_argument("--baseline", default="google/gemma-3-4b-it")
    parser.add_argument("--output",   default="evaluation_results.json")
    parser.add_argument("--run-label",   help="Internal: fine-tuned|baseline")
    parser.add_argument("--run-model",   help="Internal: model path")
    parser.add_argument("--partial-out", help="Internal: partial output file")
    args = parser.parse_args()

    if args.run_label:
        run_single(args.run_model, args.run_label, args.partial_out)
        return

    python = sys.executable
    ft_file = args.output.replace(".json", "_ft.json")
    bl_file = args.output.replace(".json", "_bl.json")

    log.info("=== Evaluating fine-tuned model ===")
    subprocess.run([python, __file__,
        "--model", args.model,
        "--run-label", "fine-tuned",
        "--run-model", args.model,
        "--partial-out", ft_file,
    ], check=True)

    log.info("=== Evaluating base model ===")
    subprocess.run([python, __file__,
        "--model", args.model,
        "--run-label", "baseline",
        "--run-model", args.baseline,
        "--partial-out", bl_file,
    ], check=True)

    with open(ft_file) as f: ft_data = json.load(f)
    with open(bl_file) as f: bl_data = json.load(f)

    print_report(ft_data["metrics"], bl_data["metrics"],
                 SCENARIOS, ft_data["results"], bl_data["results"])

    combined = {
        "timestamp": datetime.now().isoformat(),
        "fine_tuned": ft_data,
        "baseline": bl_data,
    }
    with open(args.output, "w") as f:
        json.dump(combined, f, indent=2)
    log.info(f"Full results → {args.output}")


if __name__ == "__main__":
    main()
