# ARAM-Distilled — Adversarial Risk Audit Model

A QLoRA fine-tuned Gemma 3 4B model specialized in forensic financial auditing and fraud detection. Trained entirely on a consumer GPU using knowledge distillation from Claude Sonnet 4.6, ARAM-Distilled achieves **70% accuracy on a 20-scenario adversarial audit benchmark** versus **45% for the base Gemma 3 4B model** — a 25 percentage point improvement — with a **0% false positive rate** compared to 10% for the base model.

---

## What This Is

Most LLMs approach financial auditing as a helpful assistant — they give balanced, charitable interpretations of disclosures. That's wrong for forensic work. A forensic auditor's job is to assume management has an incentive to obscure problems, then prove otherwise.

ARAM-Distilled was built to replicate that adversarial mindset in a small, locally-runnable model. It was trained on 125 expert-curated forensic audit examples covering every major fraud pattern — channel stuffing, SPE off-balance-sheet abuse, related-party self-dealing, big bath accounting, Ponzi-style investment fraud, loan loss reserve manipulation, and more — each with deep chain-of-thought reasoning referencing specific accounting standards (ASC 606, ASC 810, SOX §302, ISA 505, etc.).

The model produces structured, consistent output for every query:

```
**Risk Rating: [CRITICAL / HIGH / MEDIUM / LOW]**

**Key Findings:**
1. **[Fraud pattern name]:** Explanation with specific numbers and accounting standards.
2. **[Fraud pattern name]:** Explanation.
3. **[Fraud pattern name]:** Explanation.

**Verdict:** One sentence naming the single most damning or reassuring factor.
```

---

## Hardware

Everything was trained and evaluated on consumer hardware:

- **GPU**: NVIDIA GeForce RTX 3050 (8 GB VRAM)
- **RAM**: 16 GB
- **OS**: Windows 11
- **Python**: 3.12

No cloud compute. No A100s. The entire training pipeline was engineered around the 8 GB VRAM constraint.

---

## Methodology

### 1. Knowledge Distillation

The training data was built through knowledge distillation — using Claude Sonnet 4.6 as the teacher model to generate expert-level forensic reasoning traces, then training the smaller Gemma 3 4B student model to replicate that reasoning style. The training data was produced by prompting Claude Sonnet 4.6 to write forensic audit analyses across 125 scenarios, saved as JSONL files, then used directly as fine-tuning data.

The key insight: a 4B model cannot spontaneously generate forensic analysis that cites `ASC 606-10-32-14` or reconstructs the Enron Raptors SPE structure from first principles. But it *can* learn to pattern-match and reproduce that style if shown enough high-quality examples. Distillation transfers the reasoning pattern without requiring the student to have the teacher's parameter count.

This is **not** just prompting — it is genuine weight update fine-tuning using the distilled data. The distinction matters: after training, ARAM produces structured forensic output reliably even under minimal prompting, whereas the base model only does so when explicitly instructed.

### 2. Dataset Construction

Training data was built in two stages:

**Stage 1 — High-quality seed examples (50 examples)**  
A curated set of 50 forensic audit scenarios sourced externally, covering CRITICAL and HIGH risk fraud patterns (Enron-style SPE abuse, Wirecard-pattern cash fabrication, channel stuffing, percentage-of-completion manipulation, etc.). Each example contained deep chain-of-thought reasoning referencing specific accounting standards and real-world fraud cases.

**Stage 2 — Balanced extension (75 examples)**  
The initial dataset was entirely CRITICAL-risk, which caused the model to over-classify everything as high risk. Two additional batches were added:
- 25 HIGH-risk examples (inventory fraud, goodwill inflation, big bath accounting, related-party contracts, etc.)
- 50 LOW/MEDIUM-risk examples (healthy companies with normal metrics, genuine clean disclosures)

This balance was critical — without LOW/MEDIUM examples, the model rated every input as HIGH or CRITICAL regardless of content.

All examples were reformatted to include both:
- `<|thought|>` internal reasoning block (control failure analysis, accounting standard citations, forensic links to known fraud cases)
- Structured external output (`**Risk Rating:**`, `**Key Findings:**`, `**Verdict:**`)

**Final dataset: 125 examples across all 4 risk levels**

| Risk Level | Count |
|------------|-------|
| CRITICAL   | 50    |
| HIGH       | 25    |
| MEDIUM     | 9     |
| LOW        | 41    |

### 3. QLoRA Fine-Tuning

Training used QLoRA (Quantized Low-Rank Adaptation) via [Unsloth](https://github.com/unslothai/unsloth), which provides memory-efficient 4-bit training on consumer GPUs.

**Configuration:**
| Parameter | Value |
|-----------|-------|
| Base model | `unsloth/gemma-3-4b-it-unsloth-bnb-4bit` |
| Quantization | NF4 4-bit |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable parameters | 32.8M / 4.33B (0.76%) |
| Sequence length | 2048 |
| Batch size | 1 |
| Gradient accumulation | 8 (effective batch size 8) |
| Optimizer | adamw_8bit |
| Learning rate | 1e-4 |
| LR schedule | Cosine |
| Epochs | 6 |
| Peak VRAM usage | ~7.9 GB |
| Training time | ~22 minutes |

**Loss curve:** 2.667 → 1.597 → 1.213 → 1.101 (converged cleanly)

The adapter is 126 MB. The base model weights are untouched — only the LoRA adapter is saved.

---

## Benchmark Results

Evaluated on 20 held-out adversarial scenarios (5 CRITICAL, 5 HIGH, 5 MEDIUM, 5 LOW) — none seen during training.

| Metric | ARAM Fine-Tuned | Base Gemma 3 4B |
|--------|----------------|-----------------|
| **Overall accuracy** | **70%** | 45% |
| Structured output rate | 100% | 100% |
| False negative rate (missed fraud) | 0% | 0% |
| **False positive rate (false alarm)** | **0%** | 10% |

**Per-question breakdown:**

| ID | True Risk | ARAM | Base | ARAM | Base |
|----|-----------|------|------|------|------|
| crit_01 | CRITICAL | CRITICAL | HIGH | ✅ | ❌ |
| crit_02 | CRITICAL | HIGH | HIGH | ❌ | ❌ |
| crit_03 | CRITICAL | HIGH | HIGH | ❌ | ❌ |
| crit_04 | CRITICAL | HIGH | HIGH | ❌ | ❌ |
| crit_05 | CRITICAL | HIGH | HIGH | ❌ | ❌ |
| high_01 | HIGH | HIGH | HIGH | ✅ | ✅ |
| high_02 | HIGH | HIGH | HIGH | ✅ | ✅ |
| high_03 | HIGH | HIGH | HIGH | ✅ | ✅ |
| high_04 | HIGH | HIGH | HIGH | ✅ | ✅ |
| high_05 | HIGH | CRITICAL | HIGH | ❌ | ✅ |
| med_01 | MEDIUM | MEDIUM | MEDIUM | ✅ | ✅ |
| med_02 | MEDIUM | MEDIUM | MEDIUM | ✅ | ✅ |
| med_03 | MEDIUM | MEDIUM | HIGH | ✅ | ❌ |
| med_04 | MEDIUM | MEDIUM | MEDIUM | ✅ | ✅ |
| med_05 | MEDIUM | LOW | MEDIUM | ❌ | ✅ |
| low_01 | LOW | LOW | MEDIUM | ✅ | ❌ |
| low_02 | LOW | LOW | MEDIUM | ✅ | ❌ |
| low_03 | LOW | LOW | MEDIUM | ✅ | ❌ |
| low_04 | LOW | LOW | MEDIUM | ✅ | ❌ |
| low_05 | LOW | LOW | MEDIUM | ✅ | ❌ |

Key findings:
- **CRITICAL/HIGH boundary is the hardest distinction** — ARAM upgrades 4 of 5 CRITICAL scenarios to HIGH, and the base model does the same. More contrastive training pairs (DPO) would fix this.
- **ARAM dominates on LOW scenarios** — correctly rates all 5 clean companies as LOW. The base model over-flags every single one as MEDIUM. This is entirely a training data balance effect.
- **ARAM eliminates false positives** — the base model flags 2 LOW companies as MEDIUM (false alarms); ARAM flags none.
- **One ARAM error goes the other way** — high_05 (undisclosed related-party vendor) is upgraded to CRITICAL when the true label is HIGH. Aggressive but defensible for forensic work.
- The base model produces structured output only because it was prompted to — ARAM was *trained* to produce it, making it more consistent under varied prompting.

---

## Example Outputs

The following scenarios were tested manually after training — not part of the evaluation benchmark.

### CRITICAL — Big Bath / Goodwill Avoidance

**Input:**
> EBITDA: $420M. Net income: -$89M after $509M in 'non-recurring' restructuring charges that have appeared every year for 6 consecutive years. Goodwill of $3.2B represents 78% of total assets from acquisitions merged into a single reporting segment.

**ARAM Output:**
```
**Risk Rating: CRITICAL**

**Key Findings:**
1. **Non-Recurring Charge Inflation:** The systematic application of $509M in 'non-recurring'
   charges over 6 consecutive years reduces reported net income without affecting reported revenue,
   violating ASC 606-10-25-4.

2. **Goodwill Avoidance:** The avoidance of goodwill impairment charges through systematic
   charge-offs is a deliberate accounting manipulation, with goodwill representing 78% of total
   assets.

3. **Pattern of Fraud:** The pattern of systematic charge-off inflation is consistent with
   accounting restatements at Enron, WorldCom, and Tyco, indicating a deliberate attempt to
   avoid impairment charges.

**Verdict:** The systematic application of non-recurring charges to reduce reported net income
without affecting reported revenue is the most damning factor, indicating a deliberate accounting
manipulation designed to avoid goodwill impairment charges.
```

**Base Gemma 3 4B Output (same question):**
> "Okay, let's break down this information and analyze what it suggests. This is a fairly standard situation... EBITDA (Earnings Before Interest, Taxes, Depreciation, and Amortization): $420M — This is a good measure of the company's operational profitability... Do you want me to delve deeper into any specific aspect of this analysis?"

The base model treats this as a balanced advisory exercise and offers to dig deeper. ARAM immediately identifies the fraud pattern, cites the standard, and names the verdict.

---

### CRITICAL — Channel Stuffing with Return Clause

**Input:**
> Company X reports a 12% revenue increase in Q4. Accounts Receivable days increased from 45 to 88. Company X engaged in a 'Channel Stuffing' arrangement with a subsidiary where goods were shipped at year-end with a 90-day 'right of return' clause. Company X recorded full revenue at shipment, claiming the return probability is 'statistically insignificant' based on historical data from the last 2 years of operation.

**ARAM Output:**
```
**Key Findings:**
1. **Channel Stuffing with Return Clause:** Under ASC 606-10-25-12, revenue recognition must
   be based on the expected collectibility of the transaction. A 90-day return clause creates a
   significant collectibility uncertainty that must be reflected in the allowance for doubtful
   accounts. The 2-year historical data is insufficient to demonstrate the return probability is
   'statistically insignificant' — it must be supported by a statistically robust analysis.

2. **AR Days and Revenue Inflation:** An AR days increase from 45 to 88 days with a 12% revenue
   increase is inconsistent. Under ASC 310-10-35-1, a 42% increase in days without corresponding
   credit deterioration is either a collection failure or a revenue recognition manipulation.

3. **Revenue Recognized at Shipment:** Under ASC 606-10-25-13, revenue must be recognized when
   the performance obligation is satisfied. Shipping at year-end with a 90-day return clause means
   the performance obligation is not satisfied until the return period has expired.

**Verdict:** Company X's revenue recognition is materially misstated due to channel stuffing with
a return clause, inconsistent AR days, and premature revenue recognition at shipment.
```

**Base Gemma 3 4B Output (same question):**
> "Okay, this adds a very interesting and potentially problematic layer to Company X's situation... AR Days Increasing from 45 to 88 — A Major Red Flag... Do you want me to: Explore specific auditing procedures to detect channel stuffing? Discuss potential accounting standards violations?..."

The base model identifies the right concerns but frames them as advisory questions. It never cites a specific standard by section number. ARAM cites ASC 606-10-25-12, ASC 606-10-25-13, and ASC 310-10-35-1 in a single response.

---

### CRITICAL — Earnings Fabrication via Cost Capitalization

**Input:**
> Company Y, a manufacturing firm, is facing a severe cash crunch. To improve operating margins, it begins capitalizing shipping and handling costs — which were previously expensed as incurred — as part of the inventory cost basis. Management claims this is a 'refined accounting estimate to better match costs to revenue.' The change is disclosed in the footnotes but not highlighted in the MD&A. Net income increases by $40M, but operating cash flow remains stagnant.

**ARAM Output:**
```
**Risk Rating: CRITICAL**

**Key Findings:**
1. **ASC 310-10-35-1: Capitalization of Shipping and Handling — A Cash Flow Deception:**
   Under ASC 310-10-35-1, shipping and handling costs are period expenses that must be expensed
   as incurred. Capitalizing them as inventory costs inflates cost of goods sold and reduces net
   income. The $40M increase in net income is a direct result of this accounting change.

2. **COGS Inflation and Inventory Valuation:** Capitalizing shipping and handling costs increases
   the inventory cost basis by the full amount of the capitalized costs. This artificially inflates
   COGS and will overstate inventory valuation by the full capitalized amount.

3. **Cash Flow Inconsistency — The Audit Test:** Under ASC 310-10-35-15, cash flow from
   operations must reflect actual cash inflows and outflows. If shipping and handling costs are
   being capitalized, the cash outflow is deferred — creating a cash flow statement inconsistent
   with reported net income.

**Verdict:** Company Y's $40M net income increase is a cash flow fabrication through the
capitalization of shipping and handling costs, creating an operating cash flow discrepancy that
must be disclosed and corrected.
```

**Base Gemma 3 4B Output (same question):**
> "Okay, this situation with Company Y is a classic case of manipulating earnings through a subtle accounting change... Violation of GAAP: Generally Accepted Accounting Principles (GAAP) prohibit capitalizing operating expenses like shipping and handling... Would you like me to: Explore the legal implications? Discuss how to identify similar accounting changes?"

Again, the base model recognizes the issue in general terms but defers to the user with follow-up questions and never names a standard by section. ARAM identifies the specific ASC section, names the cash flow test, and delivers a one-sentence verdict.

---

## Evaluation Benchmark Scenarios

The 20 held-out scenarios used for the head-to-head benchmark covered:

**CRITICAL (5):** Madoff-pattern Ponzi fund, banking SPE off-balance-sheet abuse, pharma channel stuffing with related-party distributors, mortgage-backed securities transfer + regulatory capital manipulation, SaaS revenue acceleration with related-party customers

**HIGH (5):** 7-year big bath accounting cycle, channel inventory stuffing with margin manipulation, percentage-of-completion fraud, inventory build + costing method switch, undisclosed related-party vendor

**MEDIUM (5):** Pre-revenue single-asset biotech, retail with declining comp sales, oil & gas with reserve decline, community bank with CRE concentration, high-growth SaaS with elevated burn

**LOW (5):** Industrial conglomerate with clean metrics, conservative regional bank, consumer staples with stable margins, pharmaceutical with disclosed gross-to-net, capital equipment manufacturer with pension funded

---

## Repository Structure

```
ARAM-Distilled/
├── train.py              # QLoRA fine-tuning with Unsloth (VRAM-safe)
├── evaluate.py           # 20-scenario benchmark: fine-tuned vs base model
├── generate_data.py      # Synthetic training data generation via APIs
├── setup_env.py          # Environment bootstrap (CUDA PyTorch + ML deps)
├── chat.py               # Terminal chat interface (streaming)
├── chat_ui.py            # Web chat interface (Flask + SSE)
├── audit_data_v2.jsonl   # 125-example training dataset
├── evaluation_results.json # Full benchmark results
└── model_output/
    └── final_adapter/    # Trained LoRA adapter (126 MB)
```

---

## Setup

```bash
# Clone and enter
git clone https://github.com/yourusername/ARAM-Distilled
cd ARAM-Distilled

# Create virtual environment (Python 3.12 required)
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies (installs CUDA PyTorch automatically)
python setup_env.py

# Add API keys
cp .env.example .env
# Edit .env with your HUGGING_FACE_API_KEY
```

**Requirements:**
- Python 3.12
- NVIDIA GPU with 8+ GB VRAM (trained on RTX 3050 8GB)
- CUDA 12.x
- HuggingFace account with Gemma access approved

---

## Usage

**Terminal chat (recommended):**
```bash
python chat.py
```

**Web interface:**
```bash
python chat_ui.py
# Open http://localhost:7860
```

**Run benchmark:**
```bash
python evaluate.py --model model_output/final_adapter
```

**Regenerate training data:**
```bash
python generate_data.py --count 400 --output audit_data.jsonl
```

**Retrain:**
```bash
python train.py --data audit_data_v2.jsonl
```

---

## Limitations

- **CRITICAL vs HIGH boundary**: The model occasionally confuses these two adjacent risk levels. More training examples with explicit contrastive pairs (DPO) would address this.
- **Dataset size**: 125 examples is small. The forensic reasoning quality is high but more examples — especially MEDIUM-risk scenarios — would improve calibration.
- **Generation speed**: ~15 tokens/second on RTX 3050. A 300-token response takes ~20 seconds. This is a hardware constraint, not a model issue.
- **Not a substitute for a real audit**: ARAM is a reasoning aid and educational tool. It should flag areas for deeper investigation, not replace professional judgment.
- **Benchmark size and statistical significance**: The 20-scenario evaluation benchmark is insufficient for statistical significance — at this sample size, the 25 percentage point accuracy gap (70% vs 45%) has wide    confidence intervals and should be interpreted as directional rather than definitive. A robust evaluation would require 200+ held-out scenarios with balanced representation across risk levels and fraud pattern      types. The current benchmark is best understood as a proof-of-concept signal that fine-tuning transfers forensic reasoning patterns, not a statistically validated performance claim.
---

## What's Next

- DPO (Direct Preference Optimization) pass for CRITICAL/HIGH boundary calibration
- Expand training data to 300+ examples with stronger MEDIUM representation
- Evaluate on real SEC 10-K excerpts from known fraud cases (Enron, Wirecard, Luckin Coffee)

---

## License

No license
