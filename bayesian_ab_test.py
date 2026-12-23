"""
Bayesian A/B Test — Checkout Conversion (Portfolio Project)
===========================================================

Scenario: an e-commerce site tested a redesigned checkout page (B)
against the current page (A). Each visitor either converted (1) or
did not (0). Question: is B really better, and by how much?

Method
------
* Model: p_A, p_B ~ Beta(1, 1) (uniform prior — the data speaks).
  Likelihood: conversions ~ Binomial(n, p) per variant.
* Inference: NUTS sampling in PyMC (2 chains, 2,000 draws each).
* Cross-check: the Beta-Binomial posterior has a closed form,
  Beta(1 + conversions, 1 + non-conversions), so we also draw
  directly from it and compare — the two must agree.
* Decision metrics (the numbers a client actually cares about):
    - P(B > A): probability the new page is better
    - Expected uplift: relative lift of B over A
    - Expected loss of shipping B: E[max(p_A - p_B, 0)]
    - 94% HDI of the absolute uplift

Data
----
`data/ab_test.csv` is a per-visitor file (one row per visitor).
It is SYNTHETIC demo data, generated with a fixed seed
(`rng = np.random.default_rng(42)`):
    A: n = 8,542, conversions = 1,006  (11.78%)
    B: n = 8,631, conversions = 1,140  (13.21%)
To run on real data, replace the CSV with two columns
(`group`, `converted`) and re-run — no code change needed.

Run
---
    pip install -r requirements.txt
    python bayesian_ab_test.py

Outputs
-------
* Console: posterior summary + decision recommendation.
* figures/posterior_conversion.png — posterior of p_A vs p_B.
* figures/uplift.png — posterior of the absolute uplift with HDI.

Verified: Python 3.12, PyMC (see requirements.txt).
"""

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "ab_test.csv"
FIGDIR = HERE / "figures"
FIGDIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- data
rng = np.random.default_rng(42)
TRUE = {"A": (8542, 0.1198), "B": (8631, 0.1329)}  # (n, true rate)

if not DATA.exists():
    DATA.parent.mkdir(exist_ok=True)
    rows = []
    for group, (n, p) in TRUE.items():
        conv = rng.binomial(1, p, size=n)
        rows.append(pd.DataFrame({"group": group, "converted": conv}))
    pd.concat(rows, ignore_index=True).to_csv(DATA, index=False)

df = pd.read_csv(DATA)
agg = df.groupby("group")["converted"].agg(["sum", "count"])
n_a, conv_a = int(agg.loc["A", "count"]), int(agg.loc["A", "sum"])
n_b, conv_b = int(agg.loc["B", "count"]), int(agg.loc["B", "sum"])
print(f"A: {conv_a}/{n_a} = {conv_a / n_a:.4f}")
print(f"B: {conv_b}/{n_b} = {conv_b / n_b:.4f}")

# ------------------------------------------------- PyMC model (NUTS)
with pm.Model() as model:
    p_a = pm.Beta("p_a", 1, 1)
    p_b = pm.Beta("p_b", 1, 1)
    pm.Binomial("obs_a", n=n_a, p=p_a, observed=conv_a)
    pm.Binomial("obs_b", n=n_b, p=p_b, observed=conv_b)
    uplift = pm.Deterministic("uplift", p_b - p_a)
    rel_uplift = pm.Deterministic("rel_uplift", (p_b - p_a) / p_a)
    loss_b = pm.Deterministic("loss_b", pm.math.maximum(p_a - p_b, 0))
    trace = pm.sample(2000, tune=1000, chains=2, cores=2,
                      random_seed=42, progressbar=False)

post = trace.posterior
p_a_s = post["p_a"].values.ravel()
p_b_s = post["p_b"].values.ravel()
uplift_s = post["uplift"].values.ravel()
rel_s = post["rel_uplift"].values.ravel()
loss_s = post["loss_b"].values.ravel()

# --------------------------- closed-form cross-check (Beta-Binomial)
cf_a = rng.beta(1 + conv_a, 1 + n_a - conv_a, size=200_000)
cf_b = rng.beta(1 + conv_b, 1 + n_b - conv_b, size=200_000)
cf_uplift = cf_b - cf_a
print(f"\nCross-check | mean uplift MCMC {uplift_s.mean():.4f} "
      f"vs closed-form {cf_uplift.mean():.4f} "
      f"(diff {abs(uplift_s.mean() - cf_uplift.mean()):.5f})")
assert abs(uplift_s.mean() - cf_uplift.mean()) < 0.002, "MCMC disagrees with closed form!"
assert abs(p_a_s.mean() - cf_a.mean()) < 0.002
assert abs(p_b_s.mean() - cf_b.mean()) < 0.002

# ------------------------------------------------------------ summary
hdi = az.hdi(uplift_s, prob=0.94)
prob_b_better = float((p_b_s > p_a_s).mean())
print("\n===== Bayesian A/B result =====")
print(f"P(B > A)            : {prob_b_better:.3f}")
print(f"Expected uplift     : {uplift_s.mean():.4f} absolute "
      f"({rel_s.mean() * 100:.1f}% relative)")
print(f"94% HDI of uplift  : [{hdi[0]:.4f}, {hdi[1]:.4f}]")
print(f"Expected loss of B  : {loss_s.mean():.5f} (conversion-rate points)")
print(f"Posterior p_A       : {p_a_s.mean():.4f} (sd {p_a_s.std():.4f})")
print(f"Posterior p_B       : {p_b_s.mean():.4f} (sd {p_b_s.std():.4f})")
print("Recommendation      : " +
      ("SHIP B — P(B>A) > 95% and expected loss is negligible."
       if prob_b_better > 0.95 and loss_s.mean() < 0.001 else
       "KEEP TESTING — evidence is not yet strong enough to ship B."))

# ------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(p_a_s, bins=60, alpha=0.6, label=f"A (mean {p_a_s.mean():.3f})")
ax.hist(p_b_s, bins=60, alpha=0.6, label=f"B (mean {p_b_s.mean():.3f})")
ax.set_xlabel("Conversion rate")
ax.set_ylabel("Posterior draws")
ax.set_title("Posterior conversion rates: A vs B")
ax.legend()
fig.tight_layout()
fig.savefig(FIGDIR / "posterior_conversion.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(uplift_s, bins=80, alpha=0.75)
ax.axvline(0, color="red", linestyle="--", label="no difference")
ax.axvline(hdi[0], color="black", linestyle=":")
ax.axvline(hdi[1], color="black", linestyle=":", label="94% HDI")
ax.set_xlabel("Absolute uplift (p_B - p_A)")
ax.set_ylabel("Posterior draws")
ax.set_title(f"Posterior uplift — P(B>A) = {prob_b_better:.3f}")
ax.legend()
fig.tight_layout()
fig.savefig(FIGDIR / "uplift.png", dpi=150)
plt.close(fig)
print("\nFigures saved to figures/.")
