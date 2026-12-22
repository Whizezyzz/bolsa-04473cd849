"""Pronóstico a 1 y 21 sesiones, con su acierto medido fuera de muestra.

Rango         GJR-GARCH(1,1) con t de Student + simulación histórica filtrada.
Probabilidad  Regresión logística regularizada, entrenada con todas las emisoras juntas.
Prueba        Reentrenamiento anual: cada año se pronostica solo con datos anteriores.
"""
import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import modelo

PLAZOS = {"dia": 1, "mes": 21}
RUTAS = 4000


# ---------- Rango: volatilidad ----------
def ajusta(r):
    f = arch_model(r * 100, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off", show_warning=False)
    return f.params[["omega", "alpha[1]", "gamma[1]", "beta[1]"]].to_numpy()


def filtra(r, par):
    """Varianza pronosticada para cada día (v[t] usa datos hasta t-1). El último es mañana."""
    w, a, g, b = par
    x, v = r * 100, np.empty(len(r) + 1)
    v[0] = x.var()
    for t in range(len(x)):
        v[t + 1] = w + (a + g * (x[t] < 0)) * x[t] ** 2 + b * v[t]
    return v


def simula(v0, z, par, n, deriva, rng):
    w, a, g, b = par
    v, tot = np.full(RUTAS, v0), np.zeros(RUTAS)
    for _ in range(n):
        x = np.sqrt(v) * rng.choice(z, RUTAS)
        tot += x / 100 + deriva
        v = np.minimum(w + (a + g * (x < 0)) * x ** 2 + b * v, 400)
    return np.quantile(tot, [.025, .975])


def rangos(p, rng):
    r = np.log(p).diff().dropna()
    x, corte = r.to_numpy(), int(len(r) * .6)
    deriva = modelo.cetes_diario(p.index[-1:]).iloc[0]
    par, out = ajusta(x[:corte]), {}
    v = filtra(x, par)
    z = x * 100 / np.sqrt(v[:-1])
    par_hoy = ajusta(x)
    v_hoy = filtra(x, par_hoy)
    z_hoy = x * 100 / np.sqrt(v_hoy[:-1])
    for k, n in PLAZOS.items():
        ok = []
        for t in range(corte, len(x) - n + 1, 5 if n == 1 else n):
            lo, hi = simula(v[t], z[:corte], par, n, deriva, rng)
            ok.append(lo <= x[t:t + n].sum() <= hi)
        lo, hi = np.exp(simula(v_hoy[-1], z_hoy, par_hoy, n, deriva, rng))
        out[k] = {"lo": float(p.iloc[-1] * lo), "hi": float(p.iloc[-1] * hi), "ok": ok}
    return out


# ---------- Probabilidad de subir ----------
def variables(px):
    lp = np.log(px)
    r = lp.diff()
    s = r.rolling(63).std()
    merc = r.mean(axis=1)
    X = {f"r{n}": (lp - lp.shift(n)) / (s * n ** .5) for n in (1, 5, 21, 63, 252)}
    X["vol"] = np.log(r.rolling(10).std().clip(lower=1e-4) / s)
    X["max"] = lp - lp.rolling(252).max()
    for n in (1, 5, 21):
        m = merc.rolling(n).sum() / (merc.rolling(63).std() * n ** .5)
        X[f"m{n}"] = pd.DataFrame({c: m for c in px})
    return pd.concat({k: d.stack() for k, d in X.items()}, axis=1).dropna().clip(-8, 8)


def clasificador():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=500))


def direccion(px):
    X, lp, out = variables(px), np.log(px), {}
    f = X.index.get_level_values(0)
    hoy = X[f == px.index[-1]]
    for k, n in PLAZOS.items():
        fut = (lp.shift(-n) - lp).stack().dropna()
        y = (fut > 0).astype(int)
        i = X.index.intersection(y.index)
        A, b, d = X.loc[i], y.loc[i], i.get_level_values(0)
        partes = []
        for a in sorted(set(d.year))[3:]:
            ini = d[d.year == a].min()
            limite = px.index[max(px.index.get_loc(ini) - n, 0)]   # sin traslape con el futuro
            tr, te = d <= limite, d.year == a
            if tr.sum() < 1000:
                continue
            q = clasificador().fit(A[tr], b[tr]).predict_proba(A[te])[:, 1]
            base = int(b[tr].mean() > .5)
            partes.append(pd.DataFrame({"m": (q > .5) == b[te], "b": base == b[te], "d": d[te]}))
        T = pd.concat(partes)
        dif = (T.m.astype(float) - T.b.astype(float)).groupby(T.d).mean()
        pv = modelo.p_valor(dif, 21)
        q = clasificador().fit(A, b).predict_proba(hoy)[:, 1]
        out[k] = {"acierto": T.m.mean(), "base": T.b.mean(), "n": len(T), "desde": int(T.d.min().year),
                  "util": bool(pv < .05 / len(PLAZOS) and T.m.mean() > T.b.mean()),
                  "prob": dict(zip(hoy.index.get_level_values(1), q))}
    return out


def corre(series):
    rng = np.random.default_rng(12345)
    s = {c: p.dropna() for c, p in series.items() if p.notna().sum() > 1000}
    D, R = direccion(pd.DataFrame(s).ffill(limit=3)), {c: rangos(p, rng) for c, p in s.items()}
    por = {c: {k: {"prob": D[k]["prob"].get(c), "lo": R[c][k]["lo"], "hi": R[c][k]["hi"]} for k in PLAZOS} for c in s}
    res = {k: {**{x: D[k][x] for x in ("acierto", "base", "n", "desde", "util")},
               "cobertura": float(np.mean(sum((R[c][k]["ok"] for c in s), [])))} for k in PLAZOS}
    return por, res
