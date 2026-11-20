# BSM Options Pricer

A Black-Scholes-Merton pricer for European calls built from first principles, a live implied volatility surface pulled from listed options, and a Monte Carlo delta-hedging simulation that tests what happens when you sell volatility and hedge it.

![Delta-hedging simulation on MU](images/delta_hedge_mc_MU.png)

## What's in here

| File | What it does |
| --- | --- |
| `bsm.py` | Call price and all five Greeks (delta, gamma, vega, theta, rho), each derived by hand. Implied vol solver using Newton-Raphson with a Brent's-method fallback. |
| `iv_surface.py` | Pulls every listed expiry for a ticker from yfinance, backs out IV from bid/ask mids, interpolates onto a strike × expiry grid and renders a 3D surface with Plotly. |
| `delta_hedge_mc.py` | Sells an ATM call at the market's implied vol and delta hedges it daily across 10,000 paths built from the stock's own historical returns, then breaks the P&L into theta, gamma bleed and residual. |
| `tests/` | Checks each Greek against a finite-difference derivative of the price, checks the price against a textbook value, and checks that the IV solver recovers the input vol across strikes and vol levels. |

## Delta-hedging results (MU, 21-day ATM call)

Default settings. Paths come from a block bootstrap of five years of MU's daily log returns (5-day blocks, demeaned), so fat tails and volatility clustering come from the data rather than a geometric Brownian motion assumption.

- The call was sold at **52.7% implied vol**. The **median path realized 51.1%**, a little below implied.
- Even so, the **average hedged P&L is slightly negative**. The realized-vol distribution is skewed to the right, so its mean sits above its median, and a short-gamma position loses more on high-vol paths than it gains on calm ones. Most paths win small, a few lose big.
- Over the option's life, theta and carry collect about +27 per option and gamma bleed costs about −30 on average. The 5th-percentile gamma path loses more than twice that.
- The textbook vol-gap formula, Σ ½ΓS²(σ²_imp·dt − r²), explains **R² = 0.89** of path-by-path P&L. The rest comes from hedging once a day rather than continuously, and from higher-order Greeks.
- Hedging at the path's own realized vol (a look-ahead benchmark a real desk can't use) tracks C(σ_imp) − C(σ_real) more tightly than hedging at implied, which is what the theory predicts.

## Run it

```bash
pip install -r requirements.txt

python iv_surface.py --ticker MU
python delta_hedge_mc.py --ticker MU            # live ATM IV from the chain
python delta_hedge_mc.py --ticker KO --iv 0.18  # fixed IV, no option-chain call
python delta_hedge_mc.py --method rolling       # every real historical window instead of bootstrap

pytest
```

## Conventions and limits

- European calls only, no dividends.
- `z` is volatility (σ). Vega and rho are quoted per 1 vol point or rate point; theta is per year.
- The risk-free rate is a fixed input (default 4.68%), not a term structure.
- The IV surface uses mid prices and drops quotes with no bid, which thins out deep in- and out-of-the-money strikes.

## Background

I started with the textbook model and wanted to see where it breaks. Log-return histograms showed fat tails, and rolling volatility showed vol is not constant. That led to the surface (the smile and term structure BSM says shouldn't exist) and then to the hedging simulation: if vol isn't constant, what does it actually cost to sell it?
