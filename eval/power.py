"""Lesson 5.4: sample size for the guest-warning A/B test (two-proportion test).

    uv run python -m eval.power

Baselines are ASSUMPTIONS (no real data): edit them and re-run.
alpha = 0.05 two-sided, power = 0.80, equal groups.
"""
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

ALPHA, POWER = 0.05, 0.80
CASES = [  # (metric, baseline rate, relative change to detect)
    ("confirmed scam loss", 0.005, -0.30),
    ("confirmed scam loss", 0.005, -0.50),
    ("proxy: guest shares payment/contact after flag", 0.05, -0.20),
    ("guardrail: booking conversion", 0.20, -0.02),
]

print(f"{'metric':48} {'baseline':>8} {'effect':>7} {'per group':>10}")
for name, p1, rel in CASES:
    p2 = p1 * (1 + rel)
    h = abs(proportion_effectsize(p1, p2))            # Cohen's h: effect size for two proportions
    n = NormalIndPower().solve_power(effect_size=h, alpha=ALPHA, power=POWER, ratio=1.0, alternative="two-sided")
    print(f"{name:48} {p1:>8.1%} {rel:>+7.0%} {n:>10,.0f}")
