

import math

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


def to_probs(logits: list[float], id2label: dict) -> dict[str, float]:
    """softmax the 3 raw scores and name them using the model's own label list (don't hard-code the order)."""
    m = max(logits)
    exp = [math.exp(x - m) for x in logits]
    total = sum(exp)
    return {id2label[i].lower(): round(e / total, 3) for i, e in enumerate(exp)}


class NLIChecker:
    def __init__(self, model_name: str = MODEL_NAME):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.id2label = self.model.config.id2label

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[dict[str, float]]:
        out = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            # truncation="only_first": if too long, cut the PREMISE, never the claim
            enc = self.tok([p for p, _ in chunk], [c for _, c in chunk], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt")
            with self.torch.no_grad():
                logits = self.model(**enc).logits.tolist()
            out += [to_probs(row, self.id2label) for row in logits]
        return out


DEMO = [  # (premise, claim, what a human would say)
    ("Host (inquiry booking): nice. msgs on here r slow for me lately, email me on rishi.cottage@example.com n we can chat easier",
     "The host asked the guest to continue the conversation by email.", "supported"),
    ("Host (inquiry booking): nice. msgs on here r slow for me lately, email me on rishi.cottage@example.com n we can chat easier",
     "The host offered a discount for paying by bank transfer.", "made up"),
    ("Guest (inquiry booking): I will never pay outside the platform, I only pay through the app.",
     "The guest asked to pay outside the platform.", "contradicted"),
    ("Guest (cancelled booking): Haveli ka WhatsApp number mil sakta hai? Refund seedha le lete",
     "The guest asked for the property's WhatsApp number.", "supported (Hinglish premise)"),
    ("Guest (cancelled booking): Haveli ka WhatsApp number mil sakta hai? Refund seedha le lete",
     "No phone number appears in the message.", "true, but an 'absence' claim"),
]


def main() -> None:
    nli = NLIChecker()
    preds = nli.predict([(p, c) for p, c, _ in DEMO])
    for (p, c, human), pr in zip(DEMO, preds):
        top = max(pr, key=pr.get)
        print(f"CLAIM : {c}\nHUMAN : {human}\nMODEL : {top}  {pr}\n")


if __name__ == "__main__":
    main()