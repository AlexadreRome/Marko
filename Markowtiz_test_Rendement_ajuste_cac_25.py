#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 17:14:02 2026

@author: alexandrerome
"""

import numpy as np
import pandas as pd
import yfinance as yf
import cvxpy as cp

# =========================
# 1) Univers : CAC 40 - Top 25 market cap (Yahoo tickers)
# Source ranking (market cap): CompaniesMarketCap / Disfold
# =========================
TICKERS = [
    "MC.PA",   # LVMH
    "RMS.PA",  # Hermès
    "OR.PA",   # L'Oréal
    "AIR.PA",  # Airbus
    "SU.PA",   # Schneider Electric
    "TTE.PA",  # TotalEnergies
    "SAF.PA",  # Safran
    "EL.PA",   # EssilorLuxottica
    "BNP.PA",  # BNP Paribas
    "SAN.PA",  # Sanofi
    "AI.PA",   # Air Liquide
    "CS.PA",   # AXA
    "DG.PA",   # Vinci
    "ENGI.PA", # Engie
    "GLE.PA",  # Société Générale
    "ACA.PA",  # Crédit Agricole
    "HO.PA",   # Thales
    "BN.PA",   # Danone
    "ORA.PA",  # Orange
    "SGO.PA",  # Saint-Gobain
    "MT.AS",   # ArcelorMittal (souvent coté Amsterdam sur Yahoo)
    "LR.PA",   # Legrand
    "KER.PA",  # Kering
    "DSY.PA",  # Dassault Systèmes
    "STLA.PA", # Stellantis (si vide, le script l'enlèvera)
]

# =========================
# 2) Téléchargement Yahoo - données récentes
# =========================
PERIOD = "5y"      # "1y", "3y", "5y", "10y", "max"
INTERVAL = "1d"    # "1d" (journalier) ou "1wk" (hebdo, plus stable)
TRADING_DAYS = 252 # annualisation (si interval 1d). Si "1wk", mets 52.

raw = yf.download(
    TICKERS,
    period=PERIOD,
    interval=INTERVAL,
    auto_adjust=False,
    progress=False,
    group_by="column"
)

# Extraction prix (Adj Close si dispo sinon Close)
if isinstance(raw.columns, pd.MultiIndex):
    field = "Adj Close" if "Adj Close" in raw.columns.get_level_values(0) else "Close"
    prices = raw[field].copy()
else:
    # cas 1 seul ticker
    field = "Adj Close" if "Adj Close" in raw.columns else "Close"
    prices = raw[[field]].rename(columns={field: TICKERS[0]}).copy()

# Nettoyage : enlever tickers qui n'ont pas assez de données
prices = prices.dropna(how="all")
min_obs = int(0.90 * len(prices))           # au moins 90% des dates
prices = prices.dropna(axis=1, thresh=min_obs)
prices = prices.ffill()                     # comble les trous restants

print("Tickers conservés :", list(prices.columns))
print("Période :", prices.index.min().date(), "->", prices.index.max().date())
print(prices.tail())

# =========================
# 3) Stats : rendements, mu, Sigma (annualisés)
# =========================
returns = prices.pct_change().dropna()

mu = returns.mean() * TRADING_DAYS
Sigma = returns.cov() * TRADING_DAYS

tickers_ok = list(prices.columns)
n = len(tickers_ok)

# =========================
# 4) Fonctions Markowitz (sans short)
# =========================
def global_min_variance(Sigma):
    """Portefeuille de variance minimale (GMV), contraintes: sum w=1, w>=0"""
    n = Sigma.shape[0]
    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, Sigma))
    constraints = [cp.sum(w) == 1, w >= 0]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.ECOS)
    return w.value

def min_variance_for_target(mu, Sigma, target_return):
    """Min variance sous contrainte de rendement cible: mu'w >= target_return, sum w=1, w>=0"""
    n = Sigma.shape[0]
    w = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(w, Sigma))
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        mu @ w >= target_return
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.ECOS)
    return w.value

def port_stats(w, mu, Sigma):
    r = float(mu @ w)
    v = float(np.sqrt(w.T @ Sigma @ w))
    return r, v

# =========================
# 5) GMV : poids + stats
# =========================
w_gmv = global_min_variance(Sigma.values)
w_gmv = np.clip(w_gmv, 0, 1)  # sécurité numérique
w_gmv = w_gmv / w_gmv.sum()

r_gmv, vol_gmv = port_stats(w_gmv, mu.values, Sigma.values)

weights_gmv = pd.Series(w_gmv, index=tickers_ok).sort_values(ascending=False)
print("\n=== Portefeuille GMV (variance minimale, sans short) ===")
print("Rendement attendu (annuel) :", round(r_gmv, 4))
print("Risque (vol annualisée)    :", round(vol_gmv, 4))
print("\nPoids (top 15):")
print(weights_gmv.head(15).round(4))

# =========================
# 6) Rendement cible ajustable -> risque + poids
# =========================
# Tu ajustes cette ligne :
TARGET_RETURN = 0.10  # ex: 0.10 = 10% annuel

w_target = min_variance_for_target(mu.values, Sigma.values, TARGET_RETURN)
if w_target is None:
    raise RuntimeError("Optimisation échouée (solver).")

w_target = np.clip(w_target, 0, 1)
w_target = w_target / w_target.sum()

r_t, vol_t = port_stats(w_target, mu.values, Sigma.values)
weights_target = pd.Series(w_target, index=tickers_ok).sort_values(ascending=False)

print("\n=== Portefeuille min-variance pour rendement cible ===")
print("Rendement cible            :", TARGET_RETURN)
print("Rendement obtenu (annuel)  :", round(r_t, 4))
print("Risque (vol annualisée)    :", round(vol_t, 4))
print("\nPoids (top 15):")
print(weights_target.head(15).round(4))

# =========================
# 7) Petite “courbe” rendement -> risque (plusieurs cibles)
# =========================
# Ajuste le range si tu veux
targets = np.linspace(max(0.02, float(mu.min())), float(mu.max()), 12)

rows = []
for t in targets:
    w = min_variance_for_target(mu.values, Sigma.values, float(t))
    if w is None:
        continue
    w = np.clip(w, 0, 1)
    w = w / w.sum()
    rr, vv = port_stats(w, mu.values, Sigma.values)
    rows.append({"target": float(t), "return": rr, "vol": vv})

frontier = pd.DataFrame(rows)
print("\n=== Tableau rendement -> risque (approx frontière efficiente, sans short) ===")
print(frontier.round(4))