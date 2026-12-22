"""Tres plazos, cada uno con una regla fija que no se ajusta a estos datos.

corto  Reversión semanal (idea de Jegadeesh 1990 y Lehmann 1990): se activa si la semana
       cerró con una caída mayor a 1 desviación estándar. Se conserva una semana.
medio  Momentum de 12 meses (Moskowitz, Ooi y Pedersen 2012): se activa si rindió más que
       CETES en 12 meses. Se revisa cada mes.
largo  Comprar y conservar: no usa señal; prueba si la emisora le ha ganado a CETES.

Adaptaciones: sin ventas en corto, sin apalancamiento y con comisiones de GBM.
"""
import math

import numpy as np
import pandas as pd
from dateutil.easter import easter

NIVEL = 0.95
ANIO, REZAGOS = 252, 20
SESIONES = {"corto": 5, "medio": 20, "largo": 252}
COSTO = 0.0025 * 1.16          # por cada compra o venta
# Promedio anual APROXIMADO de CETES a 28 días. Actualizar cada año.
CETES = {2015: .030, 2016: .042, 2017: .067, 2018: .076, 2019: .078, 2020: .053, 2021: .044,
         2022: .077, 2023: .111, 2024: .107, 2025: .080, 2026: .066}


def cetes_diario(idx):
    ult = CETES[max(CETES)]
    return pd.Series([CETES.get(a, ult) / ANIO for a in idx.year], index=idx)


def festivos(a):
    """Días sin operación en la bolsa mexicana. Revisar contra el calendario oficial cada año."""
    lunes = lambda mes, n: pd.date_range(f"{a}-{mes:02d}-01", periods=31, freq="W-MON")[n - 1]
    pascua = pd.Timestamp(easter(a))
    fijos = ["01-01", "05-01", "09-16", "11-02", "12-12", "12-25"]
    return {*(pd.Timestamp(f"{a}-{d}") for d in fijos), lunes(2, 1), lunes(3, 3), lunes(11, 3),
            pascua - pd.Timedelta(days=3), pascua - pd.Timedelta(days=2)}


def siguiente(d):
    d = pd.Timestamp(d).normalize() + pd.offsets.BDay(1)
    while d in festivos(d.year):
        d += pd.offsets.BDay(1)
    return d


def cierra(d, freq):
    """True si d es la última sesión de su semana o mes."""
    return siguiente(d).to_period(freq) != pd.Timestamp(d).to_period(freq)


def revision(ultima, freq):
    """Próxima sesión en la que se revisa la señal."""
    d = siguiente(ultima)
    while not cierra(d, freq):
        d = siguiente(d)
    return f"{d:%Y-%m-%d}"


def vigente(cond, valida, freq):
    """Fija la señal en el último cierre de cada semana o mes COMPLETO."""
    per = pd.Series(cond.index.to_period(freq), index=cond.index)
    fin = per.ne(per.shift(-1))
    fin.iloc[-1] = cierra(cond.index[-1], freq)   # el viernes ya cuenta como cierre de semana
    return cond.astype(float).where(valida).where(fin).ffill()


def senales(p, rf):
    lp = np.log(p)
    exceso = lp - lp.shift(ANIO) - rf.rolling(ANIO).sum()
    z = (lp - lp.shift(5)) / (lp.diff().rolling(ANIO).std() * math.sqrt(5))
    return {"corto": vigente(z < -1, z.notna(), "W"),
            "medio": vigente(exceso > 0, exceso.notna(), "M"),
            "largo": pd.Series(1.0, index=p.index)}


def p_valor(x, rezagos=REZAGOS):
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


def rango(p, n):
    """Rango al 95% a n sesiones y cuántas veces acertó en el pasado."""
    r = np.log(p).diff()
    if n > 60:                 # a un año hay muy pocos casos: proyección, sin verificar
        s, c = r.std() * math.sqrt(n), cetes_diario(p.index[-1:]).iloc[0] * n
        return math.exp(c - 1.96 * s) - 1, math.exp(c + 1.96 * s) - 1, float("nan")
    s = r.ewm(span=60, min_periods=60).std() * math.sqrt(n)
    z = np.log(p.shift(-n) / p) / s
    prev = z.shift(n)          # solo resultados ya conocidos ese día
    lo, hi = prev.expanding(ANIO).quantile(.025), prev.expanding(ANIO).quantile(.975)
    ok = ((z >= lo) & (z <= hi))[z.notna() & lo.notna()]
    return (math.exp(lo.iloc[-1] * s.iloc[-1]) - 1, math.exp(hi.iloc[-1] * s.iloc[-1]) - 1,
            ok.mean() if len(ok) else float("nan"))


def evalua(p):
    p = p.dropna()
    if len(p) < 3 * ANIO:
        return {}
    r, rf, out = p.pct_change(), cetes_diario(p.index), {}
    for h, s in senales(p, rf).items():
        pos = s.shift(2)       # señal al cierre t, compra al cierre t+1, gana desde t+2
        x = (pos * (r - rf) - COSTO * pos.diff().abs().fillna(0)).dropna()
        dias = int((pos.reindex(x.index) == 1).sum())
        lo, hi, acierto = rango(p, SESIONES[h])
        out[h] = {"activa": bool(s.iloc[-1] == 1), "p": p_valor(x) if dias else 1.0,
                  "exceso": x.sum() / dias * SESIONES[h] if dias else float("nan"),
                  "anios": len(x) / ANIO, "dudoso": bool(r.abs().max() > .5),
                  "lo": lo, "hi": hi, "acierto": acierto}
    return out


def corre(series):
    m = {c: evalua(p) for c, p in series.items()}
    todas = [v for e in m.values() for v in e.values()]
    for v, a in zip(todas, holm([v["p"] for v in todas])):   # corrige por TODAS las pruebas
        v["conf1"], v["conf"] = 1 - v.pop("p"), 1 - a
        v["pasa"] = bool(v["activa"] and v["conf"] >= NIVEL and v["exceso"] > 0 and not v["dudoso"])
    return m
