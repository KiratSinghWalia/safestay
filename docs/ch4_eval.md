# SafeStay Chapter 4: Proof (evaluation report)

Synthetic data only. Small samples: read counts, not just percentages.
Reproduce everything: `uv run python -m eval.run_all` (LLM calls blocked by default; memos come from the committed cache).
Every run writes `reports/run_manifest.json`: git commit, settings, input-file hashes, and which memos (if any) were newly paid for.

## 1. What changed in Chapter 4

| Area | Change | Why |
|---|---|---|
| Harness | `eval/run_all.py`: 9 steps in order, stops at first failure, run manifest | one command reproduces every number |
| Copilot | hedge guard: a cited rule whose reason doubts itself is sent back to the LLM | a hedged citation reads as an accusation |
| Copilot | cache hits are re-checked, so new checks also cover saved memos | the cache skipped validation |
| Retrieval | detector-label safety net adds the whole rule family, not one rule | all 4 missed memo rules had never been retrieved |
| Data | data v2: 25 new scenario cards, realistic but fictional identifiers | remove synthetic shortcuts, add post-booking and Hinglish scams |
| Detector | v2 = same char TF-IDF + LR recipe on data v2, threshold 0.30 | better honest score; about a quarter fewer false alarms at the same catch rate |
| Demo | `app/streamlit_app.py`: case review + headline numbers + limits | investigators and interviewers see one case end to end |

## 2. Data v2

- 25 new cards (AI-drafted, human-checked), 2 passes x 12 conversations each: 2,380 messages, 2,563 after disguise augmentation.
- Identifiers written as `[PHONE] [UPI] [EMAIL] [LINK]` and filled from invented pools (phones 6-9 prefix, invented UPI suffixes and domains, no real brands). Same pools for every label, so an identifier never gives the label away. Leftover `.example` / `fakeupi`: none.
- Quality gate rejected 13 conversations (12 legit cards that contained a payment request, 1 phishing card without a phishing message).
- Split by card: 6 holdout cards (`*_t2`) -> test set 2; 4 cards -> val; rest -> train. Train 930 -> 2,528 rows; val 150 -> 567.
- Test set 2: 100 rows labeled blind with `label_cli`; 96% agreement with the generator. 4 rows corrected after a second look at the taxonomy (Telegram group invites written as links: contact_sharing, not phishing).
- About 80% of new rows are legit (one risky turn per conversation), so scam examples grew by roughly 400 rows, not 2,400.

## 3. Detector

### 3.1 Three models, same tests (one shared metric function)

| metric | tfidf v1 (Ch2) | tfidf v2 (new data) | encoder v2 (fine-tuned MiniLM, 3 seeds: mean [min-max]) |
|---|---|---|---|
| test 1 macro-F1 | 0.842 | **0.883** | 0.827 [0.79-0.86] |
| **test 1, synthetic clues removed** | 0.671 | **0.786** | 0.805 [0.79-0.82] |
| test 1 AUC (scam vs legit) | 0.871 | **0.904** | 0.851 |
| **test 1 at operating threshold (v1 0.40, v2 0.30): scams caught / legit wrongly flagged** | 60/60 / 21/40 | **60/60 / 16/40** | - |
| test 1 legit wrongly flagged at a fixed 0.40 | 21/40 | 13/40 (but 2 scams missed) | 6.3/40 (but 8.7 scams missed) |
| test 2 macro-F1 | 0.830 | 0.989 | 0.905 |
| test 1 Hinglish macro-F1 | 0.915 | 0.853 | 0.693 |
| test 2 Hinglish macro-F1 | 0.973 | 1.0 | 0.675 |
| minimal pairs | 5/8 | 5/8 | 3-4/8 |

Sanity check: the shared metric code reproduced Chapter 2 exactly (0.842 / 0.671).

Reading:
- **More diverse data helped most:** the honest no-clues score rose 0.671 -> 0.786, most of the Chapter 2 synthetic-shortcut gap.
- **Test 2 is optimistic:** new cards, but the same generator, prompt and identifier style as the new training data. The honest headline is test 1 with clues removed.
- **The transformer did not win.** It is weak on Romanized Hinglish (the multilingual model learned Hindi mostly in Devanagari), its scores need their own threshold, and it costs more to run. Kept char TF-IDF; next step would be a model pretrained on Romanized Hindi plus more Hinglish data.

### 3.2 Detector v2 threshold (human decides, never auto-block)

Chosen on val (data v2) with the Chapter 2 cost search: **allow below 0.30, review the rest, never auto-block.**
On val, no scam scored below 0.30; at 0.40 one scam would be auto-allowed (Rs 15,000) to save 58 reviews (Rs 2,900).

## 4. Cost per 10,000 messages at a 1% fraud rate (detector v2, threshold 0.30)

Measured: detector catch and false-flag rates on test 1. Assumed (edit in `eval/costs.py`): Rs 15,000 per missed scam,
Rs 50 per review without a memo (6 min), 3 min with a memo, Rs 1 per memo.

| reviewer miss rate | setup | queue | reviewer hours | scams missed | total Rs |
|---|---|---|---|---|---|
| any | no system | 0 | 0 | 100 | 15,00,000 |
| 0% | detector + human | 4,060 | 406 | 0 | 2,03,000 |
| 0% | detector + copilot | 4,060 | 203 | 0 | 1,05,560 |
| 10% | detector + human | 4,060 | 406 | 10 | 3,53,000 |
| 10% | detector + copilot | 4,060 | 203 | 10 | 2,55,560 |
| 20% | detector + copilot | 4,060 | 203 | 20 | 4,05,560 |

- The copilot saves about **Rs 97,000 and 203 reviewer-hours per 10,000 messages**, entirely from the assumed 6 -> 3 minute review time. That assumption must be validated with real reviewers.
- **Queue precision is 2.5%:** about 97 of every 100 reviews are normal messages. The bigger lever is detector precision, not the memo.

## 5. Copilot (pinned evaluation set: same 16 test messages for every detector)

With detector v2, 14 of the 16 are flagged. The 2 no longer flagged are both legit (`hn_pay_checkout_methods_01-c5-t1`, `-c2-t2`): two false alarms removed before the copilot runs.

| | Chapter 3 (v1) | after hedge guard (v1) | Chapter 4 final (v2) |
|---|---|---|---|
| memos | 16 | 16 | 14 |
| wrong memo sentences | 6/48 (12%) | 5/47 (11%) | **4/47 (9%)** |
| wrong and shown as supported | 1/48 (2%) | 1/47 (2%) | 1/47 (2%) |
| expected rules missed (answer key) | 4/12 | 4/12 | **0/12** |
| wrong extra rule citations | 3 | 3 | 2 (PHISH-02 over-citation; CONTACT-01 for a UPI ID) |
| hedged citations | 1 | 0 | 0 |
| checker precision / recall | 0.42 / 0.83 | 0.36 / 0.80 | 0.23 / 0.75 |

- **Missed rules 4/12 -> 0/12** came from retrieval, not the prompt: all 4 misses had never been shown to the LLM, so a post-memo "missed rule" check would have caught none. Retrieval (25-row key): right rule shown 24/25 -> 25/25; average rules shown 2.8 -> 3.9.
- **Checker precision fell** because the hedge guard removed easy catches and the new memos produced more summary false alarms (7 of 10). The demo shows unconfirmed summary sentences grey as "not verified".
- Every regenerated sentence was re-labeled (AI-drafted, human-checked, close calls marked UNSURE). Labels join on claim id **and exact text**, so a changed memo can never inherit an old label.

## 6. Where it fails (slices, `reports/ch4_slices.md`)

- **Hinglish memos:** 3/22 wrong sentences (14%) vs English 1/25 (4%); the one wrong sentence shown as supported is Hinglish.
- **Hard negatives** (legit messages that look risky): **15/21 wrongly flagged** at the 0.30 operating threshold (12/21 at 0.40) vs 1/19 ordinary legit. The largest source of review load.
- Scams caught at the 0.30 operating threshold: 60/60. (At 0.40: 58/60; disguised 16/17; Hinglish 26/28; post-booking 28/30.)

## 7. Known limits

- Synthetic data only; fictional identifiers; no platform data. I do not know the platform's internal systems.
- Small samples: 100-row test sets, 14-16 memos, 47 checked sentences. One sentence is about 2 percentage points.
- Test set 2 shares the generator with the new training data (optimistic).
- Fixes designed after seeing test errors: retrieval label net, hedge guard, data v2 cards, policy rule text.
- Claim labels and the rule answer key were AI-drafted and human-checked; several labels are UNSURE.
- Review-time savings (6 -> 3 minutes) are an assumption, not a measurement.
- Suspicious-sounding invented link names (e.g. `villa-verify.in`) misled a human labeler; labels must follow what a message asks for, not how a link sounds.

## 8. Next (backlog for Chapter 5 and after)

1. Hard negatives: more legit-but-risky-looking training data, or a second-stage check before review.
2. Evidence masking (`<PHONE>`, `<UPI>`, `<URL>`) before the classifier.
3. PHISH-02 rule text (stop "payment failed" over-citation); CONTACT-01 vs UPI IDs.
4. Checker: reduce summary false alarms; better Hinglish premises.
5. A test set from a different generator or real-world-style messages; validate review times with reviewers.
6. Romanized-Hindi encoder only if more Hinglish data is available.

LLM spend in Chapter 4: about Rs 30 for memos plus data generation (2 passes x 25 cards).
