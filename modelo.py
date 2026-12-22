"""Momentum de serie de tiempo, adaptado de Moskowitz, Ooi y Pedersen (2012).

Regla fija, sin ajustar parámetros a estos datos: al cierre de cada mes, la señal está
activa si la emisora rindió más que CETES en los últimos 12 meses. Se conserva un mes.
Diferencias con el artículo: sin ventas en corto, sin apalancamiento y con comisiones.
"""
import math

import numpy as np
import pandas as pd

NIVEL = 0.95
ANIO, PLAZO = 252, 20
COSTO = 0.0025 * 1.16          # por cada compra o venta
# Promedio anual APROXIMADO de CETES a 28 días. Actualizar cada año.
CETES = {2015: .030, 2016: .042, 2017: .067, 2018: .076, 2019: .078, 2020: .053, 2021: .044,
         2022: .077, 2023: .111, 2024: .107, 2025: .080, 2026: .066}


def cetes_diario(idx):
    ult = CETES[max(CETES)]
    return pd.Series([CETES.get(a, ult) / ANIO for a in idx.year], index=idx)


def senal(p, rf):
    """Señal vigente cada día: la del último mes COMPLETO."""
    exceso = np.log(p / p.shift(ANIO)) - rf.rolling(ANIO).sum()
    mes = p.index.to_period("M")
    fin = pd.Series(mes, index=p.index).ne(pd.Series(mes, index=p.index).shift(-1))
    fin.iloc[-1] = False       # el mes en curso todavía no termina
    s = (exceso > 0).astype(float).where(exceso.notna())
    return s.where(fin).ffill()


def p_valor(x, rezagos=PLAZO):
    """Prueba de una cola, H0: media <= 0. Error estándar de Newey-West."""
    x = np.asarray(x, float)
    n, d = len(x), x - x.mean()
    v = d @ d / n
    for k in range(1, rezagos + 1):
        v += 2 * (1 - k / (rezagos + 1)) * (d[k:] @ d[:-k]) / n
    if v <= 0:
        return 1.0
    return 0.5 * math.erfc(x.mean() / math.sqrt(v / n) / math.sqrt(2))


def holm(ps):
    """Corrige por haber probado varias emisoras a la vez."""
    orden, out, tope = np.argsort(ps), [0.0] * len(ps), 0.0
    for i, j in enumerate(orden):
        tope = max(tope, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = tope
    return out


def rango(p):
    """Rango al 95% a 20 sesiones según volatilidad actual, y cuántas veces acertó antes."""
    r = np.log(p).diff()
    s = r.ewm(span=60, min_periods=60).std() * math.sqrt(PLAZO)
    z = (np.log(p.shift(-PLAZO) / p) / s)
    prev = z.shift(PLAZO)      # solo resultados ya conocidos ese día
    lo = prev.expanding(ANIO).quantile(.025)
    hi = prev.expanding(ANIO).quantile(.975)
    ok = ((z >= lo) & (z <= hi))[z.notna() & lo.notna()]
    return (math.exp(lo.iloc[-1] * s.iloc[-1]) - 1, math.exp(hi.iloc[-1] * s.iloc[-1]) - 1,
            ok.mean() if len(ok) else float("nan"))


def evalua(p):
    p = p.dropna()
    if len(p) < 3 * ANIO:
        return None
    r, rf = p.pct_change(), cetes_diario(p.index)
    s = senal(p, rf)
    pos = s.shift(2)           # señal al cierre t, compra al cierre t+1, gana desde t+2
    x = (pos * (r - rf) - COSTO * pos.diff().abs().fillna(0)).dropna()
    dentro = pos.reindex(x.index) == 1
    lo, hi, acierto = rango(p)
    return {"activa": bool(s.iloc[-1] == 1), "p": p_valor(x) if dentro.any() else 1.0,
            "exceso": x.sum() / dentro.sum() * ANIO if dentro.any() else float("nan"),
            "anios": len(x) / ANIO, "dudoso": bool(r.abs().max() > .5),
            "lo": lo, "hi": hi, "acierto": acierto}


def corre(series):
    m = {c: evalua(p) for c, p in series.items()}
    m = {c: v for c, v in m.items() if v}
    for (c, v), a in zip(m.items(), holm([v["p"] for v in m.values()])):
        v["conf1"], v["conf"] = 1 - v.pop("p"), 1 - a
        v["pasa"] = bool(v["activa"] and v["conf"] >= NIVEL and v["exceso"] > 0 and not v["dudoso"])
    return m
