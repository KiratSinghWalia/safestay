# SafeStay

**SafeStay flags off-platform scam attempts in English and Hinglish guest–host chats and gives the investigator a fact-checked case memo, so a human decides faster without losing control.**

> Portfolio project. Synthetic data only: no scraped or real personal data. I don't know Airbnb's internal systems; the policy rules here are my own mock rules.

## What it does

1. **Detects:** a lightweight classifier scores every guest–host message for off-platform payment, contact sharing and phishing links (English and Hinglish), and sends risky ones to a human. It never blocks on its own.
2. **Explains:** for each flagged message, an LLM copilot (Claude) reads the conversation and the relevant policy rules and writes a structured case memo: what happened, the evidence, which rule applies, and a recommended action.
3. **Checks itself:** every memo sentence is fact-checked against the conversation and the rules and marked ✅ supported, ❓ unsupported or ❌ contradicted, so the investigator knows what to trust.

![Case review in the demo app](docs/screenshots/case_review.png)

## Results at a glance

| | |
|---|---|
| **Rigor** | Honest detector score rose **0.671 → 0.786** (macro-F1 with synthetic shortcuts removed); all **60/60** scams caught on the held-out test |
| **Value** | Reviewer hours **406 → 203 per 10,000 messages** at a 1% fraud rate (about ₹97k saved), *assuming* a memo cuts review time from 6 to 3 minutes |
| **Trust** | **9%** of memo sentences are wrong, but only **2%** are wrong *and* shown as checked; missed policy rules **4/12 → 0/12** |

**Honest limits:** synthetic data and small test sets (100 messages each); too many normal messages still reach review (only 2.5% of reviews are scams); the time saving is an assumption, not measured with real reviewers. Details: [evaluation report](docs/ch4_eval.md).

**Read next:** [one-page leadership memo + A/B test design](docs/leadership_memo.md) · [full evaluation report](docs/ch4_eval.md)

## Run it (3 commands, no API key needed)

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).

```bash
git clone https://github.com/KiratSinghWalia/safestay.git && cd safestay
uv sync && uv run python -m detect.train          # install, then rebuild the detector (~10 s)
uv run streamlit run app/streamlit_app.py         # demo opens at http://localhost:8501
```
The demo runs from saved memos, so it makes no LLM calls and costs nothing. To re-run every measurement: `uv run python -m eval.run_all`.

## How it works

```mermaid
flowchart LR
    A["Guest–host message"] --> B["Detector<br/>scam score 0–1"]
    B -- "below 0.30" --> C["Allow"]
    B -- "0.30 or above" --> D["Case<br/>conversation so far + evidence"]
    D --> E["Policy rules<br/>search + detector label"]
    E --> F["LLM case memo<br/>(Claude, fixed form)"]
    F --> G{"Checks<br/>format · quotes · hedging"}
    G -- "fails: retry" --> F
    G -- "passes" --> H["Fact-check<br/>every sentence"]
    H --> I["Investigator decides"]
```

| Stage | What it does | Key design choice |
|---|---|---|
| **Detector** | Scores each message with a character-level TF-IDF + logistic regression model that also sees who sent it and the booking stage | A simple, fast model beat a fine-tuned transformer here, which struggled with Hinglish typed in English letters |
| **Decision rule** | Below 0.30: allow. Otherwise: send to a human | Cut-off chosen from rupee costs (₹15k missed scam vs ₹50 review); **never auto-blocks** |
| **Case** | Collects the conversation up to the flagged message and any phone, UPI, email or link found | "Evidence found" and "flagged on wording only" are shown as different confidence levels |
| **Policy rules** | Finds the 3 most relevant of 11 mock rules by keyword search, then adds the rule family the detector points to | Every miss we found came from this step, so it was fixed here (missed rules 4/12 → 0/12) |
| **LLM memo** | Claude fills a fixed form: summary, quoted evidence, rules and why, risk, recommended action, open questions | Rejected and retried if quotes don't exist, rules weren't retrieved, or a cited rule is hedged ("may not apply") |
| **Fact-check** | Each sentence is checked against the conversation (an NLI model) and against the rule's plain-language "check" sentence | Unconfirmed summary sentences are shown grey ("not verified") because most were false alarms |
| **Investigator** | Sees everything in one screen and decides | The copilot recommends; a human decides |

<!-- Next sections (Lesson 5.2 step 3): results in detail, what I'd do with real data, limitations, next steps, repo map -->


## License

MIT for the code. All data is synthetic and generated for this project.
