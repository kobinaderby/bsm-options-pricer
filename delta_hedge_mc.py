"""
Historical Monte Carlo delta-hedging simulation.

The "engine" sells an ATM call at the market's implied vol and delta hedges it
every trading day. Stock paths are built from the ticker's own historical daily
returns (block bootstrap, or every real rolling window), so fat tails and
volatility clustering come from the data instead of a GBM assumption.

What it measures:
  * Gamma bleed  - what the short-gamma position loses to moves:  -1/2 * Gamma * dS^2
  * Theta + carry - what the position earns for holding the short option
  * Implied vs realized vol P&L - the hedged P&L is driven by
        sum_t  1/2 * Gamma_t * S_t^2 * (sigma_implied^2 * dt - return_t^2)
    so the engine makes money when realized < implied and bleeds when realized > implied.
  * Two hedging schemes are compared:
        - hedge at IMPLIED vol (what a desk can actually do; P&L is path dependent)
        - hedge at REALIZED vol (ex-post, look-ahead; P&L locks in ~ C(sigma_imp) - C(sigma_real))

Run:
    python delta_hedge_mc.py                       # MU, IV pulled from live chain
    python delta_hedge_mc.py --ticker KO --iv 0.18 # fixed IV, no option-chain call
    python delta_hedge_mc.py --method rolling      # use every real historical window
"""

import argparse
import math

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
import yfinance as yf

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Vectorized Black-Scholes (same formulas as BSM.py, but works on numpy arrays
# so thousands of paths can be priced at once)
# ---------------------------------------------------------------------------

def _d1_d2(S, K, r, T, z):
    d1 = (np.log(S / K) + (r + 0.5 * z ** 2) * T) / (z * np.sqrt(T))
    return d1, d1 - z * np.sqrt(T)

def bs_price(S, K, r, T, z):
    d1, d2 = _d1_d2(S, K, r, T, z)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def bs_delta(S, K, r, T, z):
    d1, _ = _d1_d2(S, K, r, T, z)
    return norm.cdf(d1)

def bs_gamma(S, K, r, T, z):
    d1, _ = _d1_d2(S, K, r, T, z)
    return norm.pdf(d1) / (S * z * np.sqrt(T))

def bs_theta(S, K, r, T, z):
    # per year, like BSM.theta
    d1, d2 = _d1_d2(S, K, r, T, z)
    return -(S * norm.pdf(d1) * z) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)

def bs_vega(S, K, r, T, z):
    # per 1.00 of vol (not per 1%)
    d1, _ = _d1_d2(S, K, r, T, z)
    return S * norm.pdf(d1) * np.sqrt(T)


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------

def load_log_returns(ticker, period):
    closes = yf.Ticker(ticker).history(period=period)["Close"].dropna()
    if len(closes) < 60:
        raise RuntimeError(f"Not enough price history for {ticker}")
    log_rets = np.log(closes / closes.shift(1)).dropna().to_numpy()
    return float(closes.iloc[-1]), log_rets

def fetch_atm_iv(ticker, S0, r, target_days):
    """ATM call implied vol from the live chain, expiry closest to target_days (trading)."""
    tk = yf.Ticker(ticker)
    today = datetime.today()
    target_cal = target_days * 365 / TRADING_DAYS
    best = None
    for expiry in tk.options:
        cal_days = (datetime.strptime(expiry, "%Y-%m-%d") - today).days
        if cal_days < 5:
            continue
        if best is None or abs(cal_days - target_cal) < abs(best[1] - target_cal):
            best = (expiry, cal_days)
    if best is None:
        raise RuntimeError("No usable expiries")

    expiry, cal_days = best
    calls = tk.option_chain(expiry).calls
    row = calls.iloc[(calls["strike"] - S0).abs().argsort().iloc[0]]
    bid, ask, last = row["bid"], row["ask"], row["lastPrice"]
    mid = (bid + ask) / 2 if bid > 0 and ask >= bid else last
    T = cal_days / 365
    K = row["strike"]
    iv = brentq(lambda z: bs_price(S0, K, r, T, z) - mid, 1e-4, 5.0)
    return iv, expiry, K


# ---------------------------------------------------------------------------
# Path generation from history
# ---------------------------------------------------------------------------

def block_bootstrap(log_rets, n_paths, n_steps, block, rng):
    """Stitch random contiguous blocks of real returns together (keeps vol clustering)."""
    n_blocks = math.ceil(n_steps / block)
    starts = rng.integers(0, len(log_rets) - block, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_paths, -1)[:, :n_steps]
    return log_rets[idx]

def rolling_windows(log_rets, n_steps):
    """Every real historical window of n_steps days (overlapping)."""
    n = len(log_rets) - n_steps + 1
    idx = np.arange(n)[:, None] + np.arange(n_steps)
    return log_rets[idx]

def build_paths(S0, rets):
    return S0 * np.exp(np.concatenate([np.zeros((rets.shape[0], 1)), np.cumsum(rets, axis=1)], axis=1))


# ---------------------------------------------------------------------------
# Hedging engine
# ---------------------------------------------------------------------------

def run_hedge(S, K, r, T, sigma_mark, sigma_hedge, side=-1, tc_bps=0.0):
    """
    Delta hedge one option per path, rebalanced every step.

    S           : (n_paths, n_steps+1) stock paths
    sigma_mark  : vol the option is sold/marked at (implied)
    sigma_hedge : vol used to compute hedge deltas (scalar or per-path array)
    side        : -1 = engine is short the option (market maker), +1 = long
    tc_bps      : transaction cost per share traded, in basis points of price

    Daily P&L is split into
        gamma  = side * 1/2 * Gamma * dS^2          (the bleed when short)
        theta  = side * Theta * dt + cash carry     (what you collect for it)
        resid  = everything else (discrete hedging, higher-order greeks, tc)
    """
    n_paths, n_cols = S.shape
    n_steps = n_cols - 1
    dt = T / n_steps
    tau = T - dt * np.arange(n_steps)                     # time left at each rebalance
    sh = np.broadcast_to(np.asarray(sigma_hedge, dtype=float).reshape(-1, 1), (n_paths, 1))

    St = S[:, :-1]
    dS = np.diff(S, axis=1)

    C = np.empty_like(S)
    C[:, :-1] = bs_price(St, K, r, tau, sigma_mark)
    C[:, -1] = np.maximum(S[:, -1] - K, 0.0)

    gamma = bs_gamma(St, K, r, tau, sigma_mark)
    theta = bs_theta(St, K, r, tau, sigma_mark)
    hedge = -side * bs_delta(St, K, r, tau, sh)            # shares held over each step

    trades = np.diff(np.concatenate([np.zeros((n_paths, 1)), hedge, np.zeros((n_paths, 1))], axis=1), axis=1)
    tc = np.abs(trades) * np.concatenate([St, S[:, -1:]], axis=1) * tc_bps / 1e4
    tc_step = tc[:, :-1]
    tc_step[:, -1] += tc[:, -1]                           # unwind cost lands on last day

    cash = -(side * C[:, :-1] + hedge * St)               # self-financing: portfolio starts each day at 0
    step_pnl = side * np.diff(C, axis=1) + hedge * dS + cash * r * dt - tc_step

    gamma_pnl = side * 0.5 * gamma * dS ** 2
    theta_pnl = side * theta * dt + cash * r * dt
    resid_pnl = step_pnl - gamma_pnl - theta_pnl

    # Classic "vol gap" formula: 1/2 Gamma S^2 (sigma_imp^2 dt - realized_return^2)
    vol_gap_pnl = -side * 0.5 * gamma * St ** 2 * (sigma_mark ** 2 * dt - (dS / St) ** 2)

    return {
        "step": step_pnl,
        "total": step_pnl.sum(axis=1),
        "gamma": gamma_pnl,
        "theta": theta_pnl,
        "resid": resid_pnl,
        "vol_gap": vol_gap_pnl.sum(axis=1),
        "premium": C[:, 0],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Historical Monte Carlo delta-hedge / gamma bleed simulation")
    p.add_argument("--ticker", default="MU")
    p.add_argument("--period", default="5y", help="history to sample returns from (yfinance period)")
    p.add_argument("--days", type=int, default=21, help="option life in trading days")
    p.add_argument("--moneyness", type=float, default=1.0, help="K / S0")
    p.add_argument("--r", type=float, default=0.0468)
    p.add_argument("--iv", type=float, default=None, help="implied vol to sell at; default = live ATM IV")
    p.add_argument("--paths", type=int, default=10000)
    p.add_argument("--method", choices=["bootstrap", "rolling"], default="bootstrap")
    p.add_argument("--block", type=int, default=5, help="bootstrap block length in days")
    p.add_argument("--keep-drift", action="store_true", help="don't demean historical returns")
    p.add_argument("--tc-bps", type=float, default=0.0, help="hedge transaction cost (bps of notional)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    args = p.parse_args()

    S0, log_rets = load_log_returns(args.ticker, args.period)
    hist_vol = log_rets.std() * math.sqrt(TRADING_DAYS)
    if not args.keep_drift:
        log_rets = log_rets - log_rets.mean()

    if args.iv is not None:
        sigma_imp, iv_src = args.iv, "user input"
    else:
        try:
            sigma_imp, expiry, k_iv = fetch_atm_iv(args.ticker, S0, args.r, args.days)
            iv_src = f"live ATM call, K={k_iv:g}, exp {expiry}"
        except Exception as e:
            sigma_imp, iv_src = hist_vol, f"fallback to historical vol ({e})"

    K = S0 * args.moneyness
    T = args.days / TRADING_DAYS

    rng = np.random.default_rng(args.seed)
    if args.method == "bootstrap":
        rets = block_bootstrap(log_rets, args.paths, args.days, args.block, rng)
    else:
        rets = rolling_windows(log_rets, args.days)
    S = build_paths(S0, rets)
    n_paths = S.shape[0]

    # realized vol of each path (zero-mean estimator, what the option actually "sees")
    sigma_real = np.sqrt((rets ** 2).mean(axis=1) * TRADING_DAYS)

    imp = run_hedge(S, K, args.r, T, sigma_imp, sigma_imp, tc_bps=args.tc_bps)
    rlz = run_hedge(S, K, args.r, T, sigma_imp, sigma_real, tc_bps=args.tc_bps)

    premium = imp["premium"][0]
    vega0 = bs_vega(S0, K, args.r, T, sigma_imp)
    locked_in = premium - bs_price(S0, K, args.r, T, sigma_real)   # theoretical P&L hedging at realized

    gamma_tot = imp["gamma"].sum(axis=1)
    theta_tot = imp["theta"].sum(axis=1)
    resid_tot = imp["resid"].sum(axis=1)
    fit = np.corrcoef(imp["vol_gap"], imp["total"])[0, 1] ** 2

    # ---------------- summary ----------------
    def pct(x, q):
        return np.percentile(x, q)

    print("=" * 68)
    print(f" Delta-hedge Monte Carlo: SHORT {args.days}d call on {args.ticker}")
    print("=" * 68)
    print(f" Spot S0            : {S0:,.2f}      Strike K : {K:,.2f}")
    print(f" Paths              : {n_paths:,} ({args.method}"
          + (f", block={args.block}d" if args.method == "bootstrap" else "") + ")")
    print(f" Implied vol (sold) : {sigma_imp:.2%}   [{iv_src}]")
    print(f" Hist. vol ({args.period})   : {hist_vol:.2%}")
    print(f" Realized vol paths : mean {sigma_real.mean():.2%}, median {np.median(sigma_real):.2%}, "
          f"5-95% [{pct(sigma_real, 5):.2%}, {pct(sigma_real, 95):.2%}]")
    print(f" Premium collected  : {premium:.4f}   Vega: {vega0 / 100:.4f} per vol pt")
    print("-" * 68)
    print(" P&L attribution, hedge at IMPLIED vol (per option):")
    print(f"   Theta + carry    : {theta_tot.mean():+.4f}")
    print(f"   Gamma bleed      : {gamma_tot.mean():+.4f}   "
          f"(5% worst path {pct(gamma_tot, 5):+.4f})")
    print(f"   Residual / tc    : {resid_tot.mean():+.4f}")
    print(f"   Total            : {imp['total'].mean():+.4f}  "
          f"(std {imp['total'].std():.4f}, {imp['total'].mean() / premium:+.1%} of premium)")
    print(f"   Win rate         : {(imp['total'] > 0).mean():.1%}")
    print(f"   5% VaR / CVaR    : {pct(imp['total'], 5):+.4f} / "
          f"{imp['total'][imp['total'] <= pct(imp['total'], 5)].mean():+.4f}")
    print(f"   Vol-gap formula explains R^2 = {fit:.2f} of path P&L")
    print("-" * 68)
    print(" Implied vs realized vol P&L:")
    print(f"   Hedge @ implied  : mean {imp['total'].mean():+.4f}  std {imp['total'].std():.4f}")
    print(f"   Hedge @ realized : mean {rlz['total'].mean():+.4f}  std {rlz['total'].std():.4f}  (look-ahead)")
    print(f"   Theory C(imp)-C(real): mean {locked_in.mean():+.4f}")
    print(f"   Vega approx (imp-real)*vega: mean {((sigma_imp - sigma_real) * vega0).mean():+.4f}")
    print(f"   Paths with realized > implied: {(sigma_real > sigma_imp).mean():.1%}")
    print("=" * 68)

    # ---------------- plots ----------------
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle(f"{args.ticker} short {args.days}d call, delta hedged daily — "
                 f"IV {sigma_imp:.1%} vs historical paths ({n_paths:,})", fontsize=13)

    # 1. P&L distributions
    a = ax[0, 0]
    bins = np.linspace(min(pct(imp["total"], 0.5), pct(rlz["total"], 0.5)),
                       max(pct(imp["total"], 99.5), pct(rlz["total"], 99.5)), 80)
    a.hist(imp["total"], bins=bins, alpha=0.6, label="hedge @ implied")
    a.hist(rlz["total"], bins=bins, alpha=0.6, label="hedge @ realized")
    a.axvline(0, color="k", lw=0.8)
    a.axvline(imp["total"].mean(), color="C0", ls="--")
    a.axvline(rlz["total"].mean(), color="C1", ls="--")
    a.set_title("Terminal hedged P&L")
    a.set_xlabel("P&L per option")
    a.legend()

    # 2. P&L vs realized vol
    a = ax[0, 1]
    order = np.argsort(sigma_real)
    a.scatter(sigma_real, imp["total"], s=3, alpha=0.25, label="hedge @ implied")
    a.scatter(sigma_real, rlz["total"], s=3, alpha=0.25, label="hedge @ realized")
    a.plot(sigma_real[order], locked_in[order], "k", lw=1.5, label="C(σ_imp) − C(σ_real)")
    a.axvline(sigma_imp, color="r", ls="--", label=f"implied {sigma_imp:.1%}")
    a.axhline(0, color="k", lw=0.8)
    a.set_title("P&L vs realized vol of the path")
    a.set_xlabel("realized vol")
    a.set_ylabel("P&L per option")
    a.legend(markerscale=4, fontsize=8)

    # 3. Realized vol distribution
    a = ax[0, 2]
    a.hist(sigma_real, bins=80, color="C2", alpha=0.7)
    a.axvline(sigma_imp, color="r", ls="--", label=f"implied {sigma_imp:.1%}")
    a.axvline(np.median(sigma_real), color="k", ls=":", label=f"median realized {np.median(sigma_real):.1%}")
    a.set_title("Realized vol across historical paths")
    a.set_xlabel("annualized vol")
    a.legend()

    # 4. Cumulative gamma bleed vs theta through the option's life
    a = ax[1, 0]
    days = np.arange(1, args.days + 1)
    cg = np.cumsum(imp["gamma"], axis=1)
    ct = np.cumsum(imp["theta"], axis=1)
    cn = np.cumsum(imp["step"], axis=1)
    a.plot(days, ct.mean(axis=0), color="C2", label="theta + carry")
    a.plot(days, cg.mean(axis=0), color="C3", label="gamma bleed (mean)")
    a.fill_between(days, np.percentile(cg, 5, axis=0), np.percentile(cg, 95, axis=0), color="C3", alpha=0.15, label="gamma 5–95%")
    a.plot(days, cn.mean(axis=0), "k", lw=2, label="net")
    a.axhline(0, color="k", lw=0.8)
    a.set_title("Cumulative theta vs gamma bleed")
    a.set_xlabel("trading day")
    a.set_ylabel("P&L per option")
    a.legend(fontsize=8)

    # 5. Sample cumulative P&L paths
    a = ax[1, 1]
    for i in rng.choice(n_paths, size=min(60, n_paths), replace=False):
        a.plot(np.r_[0, days], np.r_[0, cn[i]], lw=0.7, alpha=0.6)
    a.axhline(0, color="k", lw=0.8)
    a.set_title("Sample cumulative hedged P&L paths")
    a.set_xlabel("trading day")

    # 6. Vol-gap formula vs actual P&L
    a = ax[1, 2]
    a.scatter(imp["vol_gap"], imp["total"], s=3, alpha=0.25)
    lim = [min(imp["vol_gap"].min(), imp["total"].min()), max(imp["vol_gap"].max(), imp["total"].max())]
    a.plot(lim, lim, "k--", lw=1)
    a.set_title(f"Σ ½ΓS²(σ²_imp dt − r²) vs actual  (R²={fit:.2f})")
    a.set_xlabel("vol-gap formula P&L")
    a.set_ylabel("actual P&L")

    fig.tight_layout()
    out = f"delta_hedge_mc_{args.ticker}.png"
    fig.savefig(out, dpi=130)
    print(f"Saved figure -> {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
