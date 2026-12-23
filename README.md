# Bayesian A/B Test — Checkout Conversion

A complete, reproducible Bayesian A/B test in Python (PyMC): from raw
per-visitor data to a ship / don't-ship decision with honest uncertainty.

## The question

An e-commerce site tested a redesigned checkout page (**B**) against the
current page (**A**). Did B actually convert better — and by how much?

A frequentist p-value answers "is the difference unlikely under H0?"
A client wants different answers: *how likely is B better?*, *how much
better?*, and *what do we lose if we ship B and we're wrong?* This
project answers those three directly from the posterior.

## Data

`data/ab_test.csv` — one row per visitor (`group`, `converted`).
Demo data is synthetic (fixed seed, documented in the script):

| Variant | Visitors | Conversions | Rate |
|---------|----------|-------------|------|
| A (control) | 8,542 | 1,006 | 11.78% |
| B (redesign) | 8,631 | 1,140 | 13.21% |

To run on real data, drop in a CSV with the same two columns. No code
change needed.

## Method

- **Model:** `p_A, p_B ~ Beta(1, 1)`, conversions `~ Binomial(n, p)`.
  Uniform priors — the data does the talking.
- **Inference:** NUTS sampling in PyMC (2 chains × 2,000 draws).
- **Cross-check:** the Beta-Binomial posterior has a closed form,
  `Beta(1 + conversions, 1 + n − conversions)`. The script draws from
  it directly and asserts agreement with MCMC (tolerance 0.002). If the
  sampler ever drifts, the run fails loudly instead of silently.
- **Decision metrics:** P(B > A), expected absolute and relative uplift,
  94% HDI of the uplift, and the **expected loss** of shipping B.

## Results

- **P(B > A) = 0.999** — the redesign is almost certainly better.
- **Expected uplift: +1.43 percentage points** (+12.2% relative),
  94% HDI **[0.47, 2.37] points** — the whole interval is above zero.
- **Expected loss of shipping B ≈ 0.00000** — essentially nothing to
  lose by switching.
- **Recommendation: ship B.**

MCMC and the closed-form Beta-Binomial posterior agree to 5 decimal
places (mean uplift 0.0143 both ways), so the sampler is verified,
not just trusted.

## Run it

```bash
pip install -r requirements.txt
python bayesian_ab_test.py
```

Outputs: a console summary with the recommendation, plus two figures
in `figures/` — posterior conversion rates and the posterior uplift
distribution with its 94% HDI.

## What this demonstrates

- Bayesian inference with PyMC (NUTS) and a closed-form cross-check
- Decision-oriented reporting: probability, magnitude, and expected loss —
  not just a p-value
- Reproducible, client-ready code: fixed seeds, documented assumptions,
  synthetic data clearly labelled as such

## Stack

Python · PyMC · ArviZ · pandas · NumPy · Matplotlib
