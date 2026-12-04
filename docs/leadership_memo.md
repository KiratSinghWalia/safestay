# Memo: a review-assist copilot for off-platform scam messages

**To:** Fraud & Safety leadership (portfolio exercise) · **From:** Kirat Singh Walia · **Status:** prototype on synthetic data

## The problem

Scammers try to move guests off the platform: "pay me by UPI, the app is glitching", "verify your ID at this link", "message me on WhatsApp". Each one that succeeds costs a guest money and costs the platform trust. Catching them by hand means reading thousands of ordinary messages to find a few bad ones.

## What I built

A prototype that **flags risky guest–host messages (English and Hinglish), writes a case memo for each, and fact-checks every sentence** of that memo before an investigator sees it. It recommends; a person decides. It never blocks anyone on its own.

## What it would mean per 10,000 messages (at an assumed 1% scam rate)

| | No system | Flagging + human review | Flagging + review with memo |
|---|---|---|---|
| Scams reaching guests unreviewed | 100 | 0 | 0 |
| Messages reviewed | 0 | 4,060 | 4,060 |
| Reviewer hours | 0 | 406 | 203 |
| Total cost (losses + review) | ₹15,00,000 | ₹2,03,000 | ₹1,05,560 |

**The two kinds of mistakes:**
- **Missed scam (false negative):** about ₹15,000 each in losses and support. On a held-out test, 60 of 60 scams were flagged. The real risk is the reviewer: if reviewers miss 1 in 10 flagged scams, that adds about ₹1.5 lakh per 10,000 messages.
- **False alarm (false positive):** a normal message sent to review. These cost reviewer time, not guest trust, because nothing is blocked automatically. Today they are the largest cost: about 3,960 of the 4,060 reviews are normal messages (queue precision 2.5%).

**Is the memo worth it?** It costs about ₹1 per case and pays for itself if it saves **7 seconds** per review. At an assumed 3 minutes saved it frees about 200 reviewer-hours per 10,000 messages; even at 1 minute it saves about ₹30,000.

## Recommendation

**Pilot it as review-assist only, never auto-block,** in three steps:

1. **Shadow mode (2–4 weeks):** score and write memos in the background; compare them with investigator decisions. Nothing changes for guests or reviewers.
2. **Review-assist on one queue:** investigators see the memo. Measure minutes per case, decision accuracy and memo edits against a control group without memos.
3. **Guest warning A/B test:** show an in-chat warning ("never pay or share contact details outside the app") on flagged conversations, and measure whether confirmed scam losses fall without hurting bookings (design in the appendix).

**Success means:** review time down by at least 1 minute per case, no rise in missed scams, and most memos accepted without major edits.

## Risks and what would change the decision

- **Too many false alarms:** 15 of 21 normal-but-risky-looking messages (e.g. a phone number shared after booking for check-in) are flagged. If real data looks similar, invest in the detector before the memo.
- **Language gaps:** memos on Hinglish conversations had more errors (3/22 sentences vs 1/25 in English).
- **Unverified assumptions:** all results come from synthetic data and small test sets (100 messages each), and the review-time saving has not been measured with real investigators. Step 1 exists to test exactly this.
- **Stop if:** the memo saves under ~10 seconds per case, or investigators trust wrong memo sentences (today 1 in 47 sentences is wrong but marked as checked).

---

## Appendix: A/B test of an in-chat guest warning

**Question:** when a message in a guest's conversation is flagged, does showing the guest a warning ("Never pay or share contact details outside the app") reduce scam losses without costing bookings?

**Design**
- **Randomize by guest** (50/50), so one guest always sees the same experience across conversations.
- **Analyze only triggered guests:** those whose conversation had a flagged message. Control guests are logged as "would have seen the warning", so both groups are the same kind of people.
- **Primary metric:** confirmed scam loss within 30 days, per triggered guest.
- **Fast proxy:** guest sends payment or contact details after the flagged message (measurable in days).
- **Guardrails:** booking conversion (non-inferiority: may fall by at most 1 point), message volume, host complaints.
- **Run at least 2 full weeks** (weekly patterns), check the 50/50 split is real, pre-register English vs Hinglish as a segment, and wait 30 days after the last guest joins before reading the primary metric.

**Sample size** (two-sided α = 0.05, power 80%; baselines are assumptions, see `eval/power.py`)

| Metric | Assumed baseline | Effect to detect | Guests per group |
|---|---|---|---|
| Confirmed scam loss | 0.5% of triggered guests | −30% | 29,294 |
| Confirmed scam loss | 0.5% | −50% | 9,116 |
| Proxy: shares details after flag | 5% | −20% | 6,726 |
| Bookings: "no change" test | 20% | −2% relative | 155,792 |
| Bookings: non-inferiority, at most −1 point (one-sided 5%) | 20% | margin 1 point | 19,784 |

**Reading:** the scam metric is rare, so it needs about 29,000 triggered guests per group to detect a 30% drop. Testing bookings as "no change at all" would need five times that, so the guardrail is set as non-inferiority instead. Duration = (2 × guests per group) ÷ triggered guests per day, plus 30 days of follow-up.

**Decision rule:** ship the warning if scam loss (or the proxy, while confirmations accrue) falls significantly **and** bookings stay within the 1-point margin; otherwise refine the trigger (it fires mostly on normal conversations today) before re-testing.
