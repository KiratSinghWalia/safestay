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


## Results in detail

All numbers reproduce with `uv run python -m eval.run_all`; full report in [docs/ch4_eval.md](docs/ch4_eval.md).

**Detector** (test 1 = 100 hand-labeled messages from held-out scam tactics)

| | v1 (original data) | v2 (more diverse data) |
|---|---|---|
| Macro-F1 | 0.842 | **0.883** |
| Macro-F1 with synthetic shortcuts removed (honest) | 0.671 | **0.786** |
| Scams caught / normal messages wrongly flagged, at each model's cut-off | 60/60 · 21/40 | **60/60 · 16/40** |

A fine-tuned multilingual transformer (MiniLM) scored 0.827 and was weak on Hinglish typed in English letters, so the simpler model stayed: **more diverse data beat a bigger model.**

**Operations** (per 10,000 messages at a 1% fraud rate; costs: ₹15,000 per missed scam, ₹50 per 6-minute review)

| | No system | Detector + human | Detector + copilot memo |
|---|---|---|---|
| Messages reviewed | 0 | 4,060 | 4,060 |
| Reviewer hours | 0 | 406 | **203** (assumes 3 min with a memo) |
| Total cost | ₹15,00,000 lost to scams | ₹2,03,000 | **₹1,05,560** |

Only 2.5% of reviewed messages are scams, so the next gain is in the detector, not the memo.

**Copilot memos** (14 flagged test conversations, 47 sentences, each hand-labeled)

| | Before | After |
|---|---|---|
| Wrong sentences | 12% | **9%** (4/47) |
| Wrong *and* shown as checked | 2% | 2% (1/47) |
| Policy rules the memo should have cited but didn't | 4/12 | **0/12** |

## What I would do with real data

I don't know Airbnb's internal systems, so these are the questions I would start with:

1. **Base rate and ground truth:** how often do off-platform attempts happen, and how is a scam *confirmed* (guest reports, payment disputes, investigator decisions)?
2. **Today's review time:** how long does an investigator spend per case now, and what do they already see? This tests my biggest assumption (6 → 3 minutes).
3. **Signals beyond text:** account age, booking history, prior reports, payment events. Text alone flags too many normal messages.
4. **Languages:** which scripts and mixes (Hinglish, regional languages) actually appear, and in what share?
5. **Rollout:** shadow mode first (score but don't show), then review-assist for one queue, then an A/B test of an in-chat guest warning.

## Limitations

- **Synthetic data only**, generated by an LLM from scenario cards. Both test sets are small (100 messages each), and test 2 comes from the same generator as the training data, so its score (0.989) is optimistic.
- **Too many normal messages are reviewed:** 15 of 21 "looks risky but is normal" messages are flagged (for example, a phone number shared after booking for check-in).
- **Hinglish is weaker:** 3/22 Hinglish memo sentences are wrong vs 1/25 English.
- **The time saving is assumed**, not measured with real reviewers.
- **The fact-checker raises false alarms** on summary sentences; these are shown grey as "not verified".
- Some fixes were designed after looking at test errors; claim labels were drafted with an AI assistant and checked by me.

## Next steps

- Reduce false alarms on risky-looking normal messages (more such examples, or a second check before review)
- Mask phones, UPI IDs and links before the classifier, so it learns wording rather than formats
- A test set from a different generator, or real-world-style messages
- Learn from investigator decisions: preference tuning (e.g. DPO) on memos they accept or edit
- A self-serve dashboard of queue size, precision and review time by language and booking stage

## Repo map

| Folder | What's inside |
|---|---|
| `data_gen/` | scenario cards, generation prompt, quality checks, blind-labeling tool |
| `data/final/` | train / val / test 1 / test 2 (synthetic) |
| `detect/` | detector training, evaluation, cost-based cut-off |
| `policy/rules.yml` | 11 mock policy rules, each with a plain-language check |
| `copilot/` | case builder, rule retrieval, memo agent, guards, fact-checker |
| `eval/` | one-command evaluation, cost model, slices, A/B test power calculation |
| `app/` | Streamlit demo |
| `cache/memos/` | saved memos, so the demo and evaluation run without an API key |
| `docs/` | leadership memo, evaluation report, screenshots |

## How this was built

Built in five stages (data, detection, copilot, proof, ship) with an AI assistant as a pair programmer. I made the design decisions, labeled and checked the test data and memo sentences, and every number above comes from scripts in this repo.

## License

MIT for the code. All data is synthetic and generated for this project.
