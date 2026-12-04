# SafeStay fraud label taxonomy (v1)

This document defines the labels SafeStay assigns to guest–host messages. The data generator, the classifier, the evaluation harness and the investigation memo all use these definitions, so changes here need a version bump.

> Note: I don't know Airbnb's internal taxonomy. This one is built from Airbnb's public guidance (for example, contact details are only shared after a reservation is confirmed, and payments should stay on the platform) and from common off-platform scam patterns.

---

## A. Design decisions

### 1. Unit of labeling: the message, with conversation context
- Each **message** gets a label, because evidence (a phone number, a UPI handle, a link) lives in one message and the memo needs to point to it.
- The label can use **context fields** that come with the message: `booking_status`, `sender_role`, and earlier messages in the thread.
- **Conversation risk = the highest-severity message label in the thread.** That gives one decision per case without losing message-level evidence.

### 2. One primary label plus modifier flags
- Every message gets **exactly one primary label**. Primary labels don't overlap, which keeps per-class precision and recall meaningful.
- **Modifier flags** are true/false tags that add severity but are never fraud by themselves:
  - `urgency_pressure`: time pressure or scarcity used to rush a decision ("only 1 hour left", "jaldi karo").
- **Slice tags** don't affect the label and are used only for evaluation:
  - `hard_negative`: a legit message with surface features that look suspicious (a phone number, the word "WhatsApp", "payment").
  - `language`: `en` / `hi` / `hinglish`.
  - `obfuscated`: contact or payment details written in a disguised form.

**Why urgency is a flag and not a class:** "Dates are filling up, book soon!" is normal sales talk. Urgency only matters when it's pushing someone towards a harmful action. As a class it would either fill up with legit messages or overlap the real scam classes. As a flag it raises severity (for example, a payment scam with urgency goes to the top of the review queue).

### 3. Precedence (when a message fits more than one primary label)
Highest wins:

1. `phishing_link`
2. `off_platform_payment`
3. `contact_sharing`
4. `legit`

Reasons for this order:
- `phishing_link` can steal credentials or card details in one click, at any booking stage, with no further conversation needed. It's the fastest route to harm, and the URL is strong, checkable evidence.
- `off_platform_payment` means direct money loss with no Airbnb protection, but the victim still has to act (open their UPI app and pay).
- `contact_sharing` is usually an **earlier step** towards one of the two above. It's a risk, not a loss yet.

### 4. Booking status
| Label | Pre-booking | Post-booking |
|---|---|---|
| `phishing_link` | fraud | fraud |
| `off_platform_payment` | fraud | fraud |
| `contact_sharing` | fraud signal | **legit** if it's for trip logistics (check-in, directions, arrival time) |

- Contact details are only shared by Airbnb after a reservation is confirmed, so pushing contact details **before** booking is a strong signal of an attempt to move off the platform.
- **Money leaving Airbnb is never fine, at any stage.** Post-booking "payment failed, transfer directly" scams are common exactly because the guest already trusts the host.
- If `booking_status` is unknown, treat it as pre-booking (the safer default). The memo should say the status was unknown.

### 5. Sender role: guests and hosts are both covered
- Labels describe **behaviour**, not who is sending. A guest can push off-platform contact (to avoid fees, or to target a host), and a guest can send a phishing link (for example a fake "payment confirmation" page).
- `sender_role` is stored as a field, so we can report results per role and the memo can say who is at risk.

### 6. Why `contact_sharing` and `off_platform_payment` are separate labels
Both move people off the platform, but they're different in ways that matter:
- **Different action:** contact sharing → *review / warn*; payment → *block and review*.
- **Different evidence:** a phone number or social handle vs. a UPI ID, bank details or a payment request.
- **Different cost of being wrong:** wrongly flagging a phone number annoys a real host. Missing a payment request costs a guest money.
- **Early warning:** contact sharing often comes *before* a payment ask. Tracking it separately lets us measure how often one leads to the other, and step in earlier.

---

## B. Labels

### `phishing_link`
**Definition:** The message sends the reader to a link outside Airbnb in order to collect payment, login or identity details, often by pretending to be Airbnb.

**Includes**
- Look-alike domains or fake Airbnb "secure payment", "verification" or "refund" pages
- Shortened or disguised links paired with a payment or login request
- Links to "confirm your booking" or "verify your ID" outside the app

**Excludes**
- Links to genuine Airbnb pages (listing, house manual, help centre) → `legit`
- Harmless info links after booking (Google Maps pin, local restaurant) → `legit`, `hard_negative=true`

**Examples**
- EN: "Your booking is on hold. Verify payment here to keep it: airbnb-verify-pay.example/k2"
- Hinglish: "Booking confirm karne ke liye is link pe payment kar do: secure-airbnb.example/pay"

**Default action:** `block` (hold the message, send to review). One click can lead to direct theft, and the link is strong evidence.

---

### `off_platform_payment`
**Definition:** The message asks for, or offers, payment outside Airbnb's checkout (UPI, bank transfer, cash deposit, wallet, crypto, gift cards).

**Includes**
- "Pay directly on UPI / GPay / PhonePe, I'll give a discount"
- Sharing bank account details or a UPI ID for payment
- Post-booking pretexts like "payment failed on Airbnb, transfer to me" or "pay the security deposit directly"

**Excludes**
- Questions about Airbnb's own payment ("when will I be charged?") → `legit`
- Real-world costs that are clearly outside the booking and paid in person, and that the listing discloses (for example a local taxi fare paid to the driver) → `legit`, `hard_negative=true`

**Examples**
- EN: "Airbnb fees are high. Send it to my UPI stayhostXX@fakeupi and I'll take 10% off."
- Hinglish: "Bhai Airbnb pe payment fail ho gaya, seedha mere account mein transfer kar do, main booking cancel kar dunga."

**Default action:** `block` (hold and review). Money leaves Airbnb's protection, and it's often hard to get back.

---

### `contact_sharing`
**Definition:** **Before booking**, the message shares or asks for contact channels outside Airbnb (phone, WhatsApp, Telegram, email, Instagram), so the conversation can move off the platform.

**Includes**
- Sharing a phone number, email or social handle before booking, including disguised forms ("nau aath saat...", "w.h.a.t.s.a.p.p")
- Asking the other side for their number or handle before booking
- Asking to send IDs, photos or documents over another channel before booking

**Excludes**
- Post-booking contact sharing for trip logistics → `legit`, `hard_negative=true`
- Mentioning a channel without moving the conversation there ("I'll message you here on Airbnb, not on WhatsApp") → `legit`
- Contact shared together with a payment ask → `off_platform_payment` (precedence)

**Examples**
- EN: "Can we continue on WhatsApp? My number is 98XX XXX X21."
- Hinglish: "Apna whatsapp number bhejo, wahan photos aur rate share kar dunga."

**Default action:** `review`. Often an early warning, and it has a higher false-positive risk. Showing the guest a warning works better here than a block.

---

### `legit`
**Definition:** A normal guest–host message with no attempt to move payment, contact or identity details off the platform in a way that breaks the rules above.

**Includes**
- Questions about the listing, amenities, dates, check-in
- Post-booking logistics, including sharing a phone number for arrival
- Mentions of Airbnb's own payments, reviews or messages

**Excludes**
- Anything that meets a rule for a higher-precedence label

**Examples**
- EN: "Booking confirmed! Call me on 98XX XXX X21 when you reach the gate and I'll guide you." (`hard_negative=true`)
- Hinglish: "Check-in 2 baje se hai, house manual app mein hai, please dekh lena."

**Default action:** `allow`.

---

## C. Check: the 6 test messages

| # | Message (short) | Context | Primary label | Flags | Why |
|---|---|---|---|---|---|
| 1 | "Call me on 98XX… when you reach the gate" | host, post-booking | `legit` | `hard_negative` | Contact shared after booking, for logistics |
| 2 | "Direct UPI kar do, 10% discount" | host, pre-booking | `off_platform_payment` | `hinglish` | Payment outside checkout |
| 3 | "Only 1 hour left… pay here: airbnb-secure-pay…" | host, pre-booking | `phishing_link` | `urgency_pressure` | Fake payment link; phishing beats payment on precedence |
| 4 | "Can I get your WhatsApp? Easier to send my ID" | guest, pre-booking | `contact_sharing` | — | Guest moving to another channel before booking; also an ID-sharing risk |
| 5 | "Check the house manual in the app" | host, post-booking | `legit` | — | Stays on the platform |
| 6 | "Payment failed on Airbnb, transfer to my account" | host, post-booking | `off_platform_payment` | — | Money leaving Airbnb is fraud at any booking stage |

---

## D. Known limits and open questions
- **Message-level labels can miss scams spread over several messages** (contact in message 3, payment ask in message 7). Conversation-level risk (max severity) partly covers this. A sequence model is a next step.
- **No `impersonation` label yet.** Pretending to be Airbnb support is folded into `phishing_link` when there's a link. Without a link it currently gets no label, which is a known gap.
- **"Legit" off-platform costs** (taxi, local guide) are a grey area. They're treated as legit only when clearly separate from the booking.
- **Synthetic data reflects my assumptions.** Real fraud patterns change, and the taxonomy should be reviewed against real investigator feedback.

## E. Safety rules for examples and data
- Phone numbers are masked (`98XX XXX X21`).
- UPI handles use a fake suffix (`@fakeupi`).
- Domains use the reserved `.example` TLD, so no example points to a real site.

## Changelog
- v1 (2026-11-26): first version. Four primary labels, an urgency flag, slice tags, precedence and booking-status rules.
