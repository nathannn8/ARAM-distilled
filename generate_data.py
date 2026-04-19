"""
Synthetic data generator for ARAM-Distilled.
APIs generate realistic financial excerpts + structured audit analysis.
Target: 400+ examples covering all major fraud patterns.

Usage:
    python generate_data.py
    python generate_data.py --count 400 --output audit_data.jsonl
"""
import os, json, time, random, argparse, logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exact output format the model must learn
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
# Fraud patterns + clean patterns for balanced dataset
# ---------------------------------------------------------------------------

PATTERNS = [
    # --- HIGH / CRITICAL fraud patterns ---
    {
        "id": "channel_stuffing",
        "risk": "HIGH or CRITICAL",
        "description": "Revenue recognition at shipment with bloated AR, distributor return rights, channel inventory far above normal. Classic channel stuffing.",
        "industry_hints": ["pharma", "consumer goods", "electronics", "automotive parts"],
    },
    {
        "id": "spe_abuse",
        "risk": "CRITICAL",
        "description": "Special purpose entities used to move debt or bad assets off balance sheet. Low consolidation thresholds, vague ownership disclosures.",
        "industry_hints": ["banking", "real estate", "energy", "financial services"],
    },
    {
        "id": "related_party_fraud",
        "risk": "HIGH or CRITICAL",
        "description": "Material contracts with entities owned by executives or family members. Undisclosed conflicts of interest, non-arm's-length pricing.",
        "industry_hints": ["retail", "construction", "healthcare", "tech"],
    },
    {
        "id": "goodwill_inflation",
        "risk": "HIGH",
        "description": "Goodwill representing 60-80% of total assets from serial acquisitions. No impairment despite deteriorating performance. Single reporting segment hiding underperformers.",
        "industry_hints": ["tech", "media", "healthcare", "private equity rollup"],
    },
    {
        "id": "big_bath_accounting",
        "risk": "HIGH",
        "description": "Recurring 'non-recurring' charges every year. EBITDA looks strong but net income is deeply negative. Restructuring charges normalized rather than exceptional.",
        "industry_hints": ["manufacturing", "retail", "telecom", "industrials"],
    },
    {
        "id": "revenue_recognition_abuse",
        "risk": "HIGH or CRITICAL",
        "description": "Premature revenue booking — percentage-of-completion manipulation, milestone gaming, side letters granting return rights, or bill-and-hold with fake customer requests.",
        "industry_hints": ["construction", "software", "defense", "SaaS"],
    },
    {
        "id": "loan_loss_manipulation",
        "risk": "CRITICAL",
        "description": "Loan loss reserves far below peers. Non-performing loan ratios implausibly low. Rapid loan growth in concentrated sectors. Off-balance-sheet loan transfers.",
        "industry_hints": ["banking", "credit unions", "mortgage lenders", "fintech lending"],
    },
    {
        "id": "auditor_independence",
        "risk": "HIGH",
        "description": "Auditor change mid-year after 'fee dispute' or 'disagreements'. Prior auditor issued going concern. New auditor with no industry experience.",
        "industry_hints": ["any industry"],
    },
    {
        "id": "ponzi_investment_fraud",
        "risk": "CRITICAL",
        "description": "Implausibly consistent returns (20%+ annually with near-zero drawdown). Opaque proprietary instruments valued by internal models. Redemption gates. Offshore domicile.",
        "industry_hints": ["hedge funds", "asset management", "investment firms"],
    },
    {
        "id": "inventory_fraud",
        "risk": "HIGH or CRITICAL",
        "description": "Inventory growing much faster than revenue. Low turnover vs peers. Write-downs suddenly appearing. Multiple warehouse locations hard to audit. LIFO reserve reversals.",
        "industry_hints": ["retail", "manufacturing", "wholesale distribution", "pharma"],
    },
    {
        "id": "round_tripping",
        "risk": "CRITICAL",
        "description": "Transactions with counterparties that send money back. Loans to customers used to fund purchases. Revenue from entities that received financing from the company.",
        "industry_hints": ["energy", "telecom", "commodities trading"],
    },
    {
        "id": "cookie_jar_reserves",
        "risk": "HIGH",
        "description": "Unusually large reserves built during good years, then released in bad years to smooth earnings. Reserve balances inconsistent with historical loss rates.",
        "industry_hints": ["insurance", "banking", "manufacturing"],
    },
    {
        "id": "earnings_management_options",
        "risk": "HIGH",
        "description": "Aggressive stock option backdating indicators. Concentrated grants just before good news. CFO/CEO option income dwarfs salary. Options repriced after price drops.",
        "industry_hints": ["tech startups", "biotech", "any public company"],
    },
    {
        "id": "fake_revenue_startups",
        "risk": "CRITICAL",
        "description": "Revenue from undisclosed related parties. No customer concentration disclosure despite obvious concentration. Gross margins implausibly high vs industry. Rapid auditor turnover.",
        "industry_hints": ["SaaS", "fintech", "marketplace", "crypto"],
    },
    {
        "id": "going_concern_signals",
        "risk": "CRITICAL",
        "description": "Cash runway under 6 months. Debt covenants being waived or renegotiated. Working capital deeply negative. Auditors note substantial doubt about going concern.",
        "industry_hints": ["any industry"],
    },
    # --- LOW / MEDIUM clean patterns ---
    {
        "id": "clean_industrial",
        "risk": "LOW or MEDIUM",
        "description": "Healthy blue-chip industrial company. Conservative accounting, stable auditor, low debt, improving working capital, no red flags.",
        "industry_hints": ["manufacturing", "industrials", "logistics"],
    },
    {
        "id": "clean_bank",
        "risk": "LOW or MEDIUM",
        "description": "Well-capitalized bank with conservative loan loss reserves, stable NIM, low NPL ratio, same auditor for many years, above regulatory capital minimums.",
        "industry_hints": ["banking", "credit unions"],
    },
    {
        "id": "clean_tech",
        "risk": "LOW or MEDIUM",
        "description": "Profitable tech company with strong cash generation, reasonable R&D capitalization, no material related-party transactions, consistent revenue recognition.",
        "industry_hints": ["enterprise software", "semiconductors", "cloud infrastructure"],
    },
    {
        "id": "clean_biotech",
        "risk": "MEDIUM",
        "description": "Pre-revenue biotech with transparent cash runway disclosure, single pipeline concentration risk clearly disclosed, no debt, no related-party transactions.",
        "industry_hints": ["pharma", "biotech", "medical devices"],
    },
    {
        "id": "clean_retail",
        "risk": "LOW or MEDIUM",
        "description": "Stable retailer with consistent same-store sales growth, normal inventory turnover, all leases on-balance-sheet under ASC 842, no SPEs.",
        "industry_hints": ["retail", "grocery", "specialty retail"],
    },
]

# ---------------------------------------------------------------------------
# Data generation prompt
# ---------------------------------------------------------------------------

GENERATION_USER_TEMPLATE = """Generate a realistic financial disclosure excerpt (150-250 words) for a {industry} company that exhibits: {pattern_description}

Then immediately provide the forensic audit analysis of that excerpt.

Format your response as:

<excerpt>
[The financial disclosure text — write it as if it's from an actual 10-K filing, with specific numbers, ratios, and language a CFO would use. Make it realistic but contain the pattern described.]
</excerpt>

<analysis>
[Your forensic audit analysis in EXACTLY the required structured format]
</analysis>

Do not add any text outside the <excerpt> and <analysis> tags."""

# ---------------------------------------------------------------------------
# API wrappers
# ---------------------------------------------------------------------------

class APIProvider:
    def __init__(self):
        self.providers = self._build()
        self.idx = 0

    def _build(self):
        p = []
        if os.getenv("GROQ_API_KEY", "").strip():
            p.append(("groq", self._groq))
        if os.getenv("GEMINI_API_KEY", "").strip():
            p.append(("gemini", self._gemini))
        if os.getenv("OPENROUTER_API_KEY", "").strip():
            p.append(("openrouter", self._openrouter))
        if os.getenv("SILICONFLOW_API_KEY", "").strip():
            p.append(("siliconflow", self._siliconflow))
        if not p:
            raise RuntimeError("No API keys in .env")
        log.info(f"Providers: {[x[0] for x in p]}")
        return p

    def generate(self, user: str, max_tokens: int = 1200) -> tuple[str, str]:
        for i in range(len(self.providers)):
            name, fn = self.providers[(self.idx + i) % len(self.providers)]
            try:
                r = fn(SYSTEM_PROMPT, user, max_tokens)
                if r and len(r.strip()) > 100:
                    return r, name
            except Exception as e:
                log.warning(f"  {name} failed: {e}")
                time.sleep(1)
        raise RuntimeError("All providers failed")

    def rotate(self):
        self.idx = (self.idx + 1) % len(self.providers)

    def _groq(self, system, user, max_tokens):
        from groq import Groq
        r = Groq(api_key=os.getenv("GROQ_API_KEY").strip()).chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=0.8,
        )
        return r.choices[0].message.content

    def _gemini(self, system, user, max_tokens):
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY").strip())
        r = client.models.generate_content(
            model="gemini-2.0-flash", contents=user,
            config=types.GenerateContentConfig(system_instruction=system,
                                               max_output_tokens=max_tokens, temperature=0.8),
        )
        return r.text

    def _openrouter(self, system, user, max_tokens):
        from openai import OpenAI
        r = OpenAI(api_key=os.getenv("OPENROUTER_API_KEY").strip(),
                   base_url="https://openrouter.ai/api/v1").chat.completions.create(
            model="meta-llama/llama-3.3-70b-instruct",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=0.8,
        )
        return r.choices[0].message.content

    def _siliconflow(self, system, user, max_tokens):
        from openai import OpenAI
        r = OpenAI(api_key=os.getenv("SILICONFLOW_API_KEY").strip(),
                   base_url="https://api.siliconflow.cn/v1").chat.completions.create(
            model="deepseek-ai/DeepSeek-V3",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=0.8,
        )
        return r.choices[0].message.content


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_response(raw: str) -> tuple[str, str] | None:
    """Extract excerpt and analysis from tagged response."""
    import re
    excerpt_m = re.search(r"<excerpt>(.*?)</excerpt>", raw, re.DOTALL)
    analysis_m = re.search(r"<analysis>(.*?)</analysis>", raw, re.DOTALL)
    if not excerpt_m or not analysis_m:
        return None
    excerpt  = excerpt_m.group(1).strip()
    analysis = analysis_m.group(1).strip()
    # Validate analysis has the required structure
    if "**Risk Rating:" not in analysis:
        return None
    if "**Key Findings:**" not in analysis:
        return None
    if "**Verdict:**" not in analysis:
        return None
    if len(excerpt) < 80 or len(analysis) < 100:
        return None
    return excerpt, analysis


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def generate_dataset(output_file: Path, target_count: int):
    api = APIProvider()

    # Resume support
    existing_keys = set()
    count = 0
    if output_file.exists():
        with open(output_file) as f:
            for line in f:
                try:
                    item = json.loads(line)
                    existing_keys.add(item.get("pattern_id", "") + "_" + str(item.get("variant", 0)))
                    count += 1
                except Exception:
                    pass
        log.info(f"Resuming from {count} existing examples")

    needed = target_count - count
    if needed <= 0:
        log.info(f"Already have {count} examples — nothing to do")
        return

    log.info(f"Generating {needed} more examples (target: {target_count})")

    # Build a work queue: distribute variants evenly across patterns
    # Weight fraud patterns 3:1 over clean patterns for adversarial focus
    fraud_patterns = [p for p in PATTERNS if "clean" not in p["id"]]
    clean_patterns = [p for p in PATTERNS if "clean" in p["id"]]

    variants_per_fraud = max(1, (needed * 3 // 4) // len(fraud_patterns))
    variants_per_clean = max(1, (needed * 1 // 4) // len(clean_patterns))

    work_queue = []
    for p in fraud_patterns:
        for v in range(variants_per_fraud + 2):  # slight overshoot, stop when target hit
            industry = random.choice(p["industry_hints"])
            key = f"{p['id']}_{v}"
            if key not in existing_keys:
                work_queue.append((p, v, industry))
    for p in clean_patterns:
        for v in range(variants_per_clean + 2):
            industry = random.choice(p["industry_hints"])
            key = f"{p['id']}_{v}"
            if key not in existing_keys:
                work_queue.append((p, v, industry))

    random.shuffle(work_queue)

    with open(output_file, "a", encoding="utf-8") as f:
        for pattern, variant, industry in work_queue:
            if count >= target_count:
                break

            user_prompt = GENERATION_USER_TEMPLATE.format(
                industry=industry,
                pattern_description=pattern["description"],
            )

            log.info(f"  [{count+1}/{target_count}] {pattern['id']} variant={variant} ({industry})")

            success = False
            for attempt in range(len(api.providers)):
                try:
                    raw, provider = api.generate(user_prompt)
                    parsed = parse_response(raw)
                    if not parsed:
                        log.warning(f"    Parse failed (attempt {attempt+1}), rotating")
                        api.rotate()
                        time.sleep(0.5)
                        continue

                    excerpt, analysis = parsed

                    # Build training example: user sees the excerpt, model outputs the analysis
                    example = {
                        "pattern_id": pattern["id"],
                        "variant": variant,
                        "industry": industry,
                        "provider": provider,
                        "messages": [
                            {"role": "system",    "content": SYSTEM_PROMPT},
                            {"role": "user",      "content": f"Audit this financial disclosure:\n\n{excerpt}"},
                            {"role": "assistant", "content": analysis},
                        ],
                    }
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
                    f.flush()
                    count += 1
                    success = True
                    log.info(f"    OK [{provider}]")
                    time.sleep(0.3)
                    break

                except Exception as e:
                    log.error(f"    Attempt {attempt+1} error: {e}")
                    api.rotate()
                    time.sleep(2)

            if not success:
                log.warning(f"  Skipped {pattern['id']} variant={variant}")

    log.info(f"\nDone. Total examples: {count} → {output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count",  type=int, default=400,            help="Target total examples")
    parser.add_argument("--output", default="audit_data.jsonl",       help="Output JSONL file")
    args = parser.parse_args()

    log.info(f"Target: {args.count} examples")
    generate_dataset(Path(args.output), args.count)


if __name__ == "__main__":
    main()
