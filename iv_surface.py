"""
Live implied volatility surface from a ticker's listed call options.

Pulls every expiry from yfinance, backs out IV for each call with bsm.IV,
interpolates onto a strike x expiry grid and plots it with Plotly.

Run:
    python iv_surface.py                 # MU
    python iv_surface.py --ticker KO
    python iv_surface.py --save surface.html
"""

import argparse
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import yfinance as yf
from scipy.interpolate import griddata

from bsm import IV


def collect_ivs(symbol, r):
    ticker = yf.Ticker(symbol)
    S = ticker.history(period="1d")["Close"].iloc[-1]
    today = datetime.today()
    results = []

    for expiry in ticker.options:
        expiry_date = datetime.strptime(expiry, "%Y-%m-%d")
        T = (expiry_date - today).days / 365

        if T <= 0:
            continue

        chain = ticker.option_chain(expiry)

        for _, row in chain.calls.iterrows():
            bid, ask, last = row["bid"], row["ask"], row["lastPrice"]

            if bid > 0 and ask > 0 and ask >= bid:
                mid = (bid + ask) / 2
            elif last > 0:
                mid = last
            else:
                continue

            K = row["strike"]

            try:
                iv = IV(S, K, r, T, mid)
            except (ValueError, RuntimeError):
                continue

            if iv is None or iv <= 0 or iv > 5:
                continue

            results.append((K, T, iv))

    if not results:
        raise RuntimeError(f"No usable option quotes for {symbol}")
    return results


def plot_surface(symbol, results):
    K_vals, T_vals, IV_vals = zip(*results)
    K_arr = np.array(K_vals)
    T_arr = np.array(T_vals)
    IV_arr = np.array(IV_vals)

    K_grid = np.linspace(K_arr.min(), K_arr.max(), 60)
    T_grid = np.linspace(T_arr.min(), T_arr.max(), 60)
    K_mesh, T_mesh = np.meshgrid(K_grid, T_grid)

    IV_mesh = griddata(
        (K_arr, T_arr), IV_arr,
        (K_mesh, T_mesh),
        method="linear"
    )

    fig = go.Figure(data=[go.Surface(
        x=K_mesh,
        y=T_mesh,
        z=IV_mesh,
        colorscale="Viridis",
        colorbar=dict(title="IV")
    )])

    fig.add_trace(go.Scatter3d(
        x=K_arr,
        y=T_arr,
        z=IV_arr,
        mode="markers",
        marker=dict(size=2, color="black"),
        name="raw IVs"
    ))

    fig.update_layout(
        title=f"{symbol} Implied Volatility Surface",
        scene=dict(
            xaxis_title="Strike (K)",
            yaxis_title="Time to Expiry (yrs)",
            zaxis_title="Implied Volatility"
        ),
        width=900,
        height=700
    )
    return fig


def main():
    p = argparse.ArgumentParser(description="Live implied volatility surface")
    p.add_argument("--ticker", default="MU")
    p.add_argument("--r", type=float, default=0.0468, help="risk-free rate")
    p.add_argument("--save", default=None, help="write the interactive plot to this .html file")
    args = p.parse_args()

    results = collect_ivs(args.ticker, args.r)
    fig = plot_surface(args.ticker, results)
    if args.save:
        fig.write_html(args.save)
        print(f"Saved -> {args.save}")
    fig.show()


if __name__ == "__main__":
    main()
