"""Patrones y escenarios, adaptados a cierres diarios del paquete Day Trader skill
(Jake Schincariol, licencia MIT; ver .claude/skills/ORIGEN.md).

patrones    Las 5 reglas de trader-scanner "daily", con sus umbrales originales sin ajustar.
escenarios  Idea de trader-timemachine y trader-exit: si se fija un límite de baja y una meta,
            ¿cuál se alcanza primero? 10,000 réplicas y lo que pasó de verdad en el pasado.

Cambios frente al original: usa cierres diarios y no barras de 5 minutos, así que un nivel solo
cuenta si el CIERRE lo cruza; la distancia sale de la volatilidad (sin máximos y mínimos no hay ATR);
las réplicas se ajustan a esa misma volatilidad y su tendencia es la de CETES, para no suponer que la
racha sigue; y suma comisiones.
"""
import math

import numpy as np
import pandas as pd

import modelo

PATRONES = {"breakout_20d": "Máximo de 20 días", "bull_flag": "Pausa tras un alza fuerte",
            "reclaim_ma20": "Recuperó su promedio de 20 días", "oversold": "Sobreventa",
            "oversold_bounce": "Rebote tras sobreventa"}
PLAZO = modelo.SESIONES["medio"]          # 20 sesiones, igual que el resto del panel
COMISION = 2 * modelo.COSTO               # compra y venta
REPLICAS, SEMILLA, METAS = 10_000, 19, (1, 2)


# ---------- Patrones ----------
def rsi(p, n=14):
    """RSI de Wilder, con el mismo arranque que trader-scanner."""
    d = np.diff(p.to_numpy(float))
    g, b, out = np.maximum(d, 0), np.maximum(-d, 0), np.full(len(p), np.nan)
    if len(d) < n:
        return pd.Series(out, index=p.index)
    ag, ab = g[:n].mean(), b[:n].mean()
    for i in range(n - 1, len(d)):
        if i >= n:
            ag, ab = (ag * (n - 1) + g[i]) / n, (ab * (n - 1) + b[i]) / n
        out[i + 1] = 100 - 100 / (1 + ag / ab) if ab else 100.0
    return pd.Series(out, index=p.index)


def patrones(p):
    """Qué reglas se cumplen cada día, solo con cierres disponibles hasta ese día."""
    m20, r, ayer, u5 = p.rolling(20).mean(), rsi(p), p.shift(1), p.rolling(5)
    return pd.DataFrame({
        "breakout_20d": p > ayer.rolling(20).max(),
        "bull_flag": (p.shift(5) / p.shift(15) - 1 > .10) & ((u5.max() - u5.min()) / p < .05),
        "reclaim_ma20": (ayer < m20.shift(1)) & (p > m20),
        "oversold": r < 30,
        "oversold_bounce": (r.shift(1) < 30) & (p > ayer)})


def separa(activo, n=PLAZO):
    """Deja el primer día de cada aparición y descarta las que se enciman."""
    out, libre = np.zeros(len(activo), bool), 0
    for i in np.flatnonzero(activo.to_numpy()):
        if i >= libre:
            out[i], libre = True, i + n
    return pd.Series(out, index=activo.index)


def mide(series):
    """Resultado a 20 sesiones de cada patrón contra comprar cualquier día, con las emisoras juntas."""
    dif, res = {k: [] for k in PATRONES}, {k: [] for k in PATRONES}
    for p in series.values():
        t = patrones(p)
        neto = p.shift(-1 - PLAZO) / p.shift(-1) - 1 - COMISION     # compra al cierre siguiente
        for k in PATRONES:
            x = neto[separa(t[k])].dropna()
            res[k].append(pd.DataFrame({"x": x, "base": neto.mean(), "gana_base": (neto.dropna() > 0).mean()}))
            dif[k].append((x - neto.mean()).reindex(p.index))
    out = {}
    for k in PATRONES:
        r, d = pd.concat(res[k]), pd.concat(dif[k], axis=1, sort=True).mean(axis=1).fillna(0)
        out[k] = {"nombre": PATRONES[k], "casos": len(r), "prom": r.x.mean(), "base": r.base.mean(),
                  "gana": (r.x > 0).mean(), "gana_base": r.gana_base.mean(),
                  "p": modelo.p_valor(d, PLAZO + 1) if d.abs().sum() else 1.0}
    for v, a in zip(out.values(), modelo.holm([v["p"] for v in out.values()])):
        v["util"] = bool(a < .05 and v["prom"] > v["base"] and v["casos"] >= 30)
        del v["p"]
    return out


# ---------- Escenarios ----------
def distancia(r):
    """Movimiento típico de dos semanas según las últimas 60 sesiones."""
    return r.rolling(60).std() * math.sqrt(10)


def primero(rel, d, k):
    """rel: cierres entre precio de entrada (casos x sesiones). Devuelve (meta, límite) y el resultado neto."""
    d = np.reshape(d, (-1, 1))
    sube, baja = rel >= 1 + k * d, rel <= 1 - d
    toca = sube | baja
    i = np.where(toca.any(axis=1), toca.argmax(axis=1), rel.shape[1] - 1)
    f = np.arange(len(rel))
    return sube[f, i], baja[f, i], rel[f, i] - 1 - COMISION


def replica(r, n, rng, deriva):
    """Caminos de PLAZO sesiones: movimientos diarios de su último año, a la volatilidad de hoy."""
    z = (r - r.mean()) * r[-60:].std() / r.std() + deriva
    return np.exp(np.cumsum(rng.choice(z, (n, PLAZO)), axis=1))


def escenario(p):
    lp = np.log(p)
    r, x = lp.diff(), p.to_numpy()
    d, rf = distancia(r), modelo.cetes_diario(p.index)
    hoy, precio = float(d.iloc[-1]), float(x[-1])
    sim = replica(r.tail(modelo.ANIO).to_numpy(), REPLICAS, np.random.default_rng(SEMILLA), rf.iloc[-1])
    ini = np.arange(60, len(x) - PLAZO)
    ini = ini[d.to_numpy()[ini] > 0]
    real = np.stack([x[ini + j] / x[ini] for j in range(1, PLAZO + 1)], axis=1)
    metas = []
    for k in METAS:
        m, l, neto = primero(sim, hoy, k)
        hm, hl, hn = primero(real, d.to_numpy()[ini], k)
        metas.append({"k": k, "meta": precio * (1 + k * hoy), "sim": [m.mean(), l.mean()], "neto": neto.mean(),
                      "real": [hm.mean(), hl.mean()], "neto_real": hn.mean(),
                      "necesita": (hoy + COMISION) / ((k + 1) * hoy)})
    _, l, neto = primero(sim, hoy, 1)
    return {"d": hoy, "limite": precio * (1 - hoy), "salida": float(neto[l].mean() + COMISION) if l.any() else -hoy,
            "metas": metas, "casos": len(ini) // PLAZO}


def calibra(series):
    """¿Las réplicas se parecen a la realidad? Compara ambas en fechas pasadas que no se enciman."""
    rng, dice, paso = np.random.default_rng(SEMILLA), {k: [] for k in METAS}, {k: [] for k in METAS}
    for p in series.values():
        r, x = np.log(p).diff(), p.to_numpy()
        d, rf, rr = distancia(r).to_numpy(), modelo.cetes_diario(p.index).to_numpy(), r.to_numpy()
        for t in range(modelo.ANIO, len(x) - PLAZO, PLAZO):
            if not d[t] > 0:
                continue
            sim = replica(rr[t - modelo.ANIO + 1:t + 1], 1000, rng, rf[t])
            for k in METAS:
                dice[k].append([a.mean() for a in primero(sim, d[t], k)[:2]])
                paso[k].append([a[0] for a in primero(x[None, t + 1:t + 1 + PLAZO] / x[t], d[t], k)[:2]])
    return [{"k": k, "dice": np.mean(dice[k], axis=0).tolist(), "paso": np.mean(paso[k], axis=0).tolist(),
             "n": len(dice[k])} for k in METAS]


def corre(series):
    s = {c: p.dropna() for c, p in series.items()}
    por = {}
    for c, p in s.items():
        t = patrones(p).iloc[-1]
        por[c] = {"patrones": [k for k in PATRONES if t[k]], **escenario(p)}
    return por, {"patrones": mide(s), "calibra": calibra(s), "replicas": REPLICAS, "plazo": PLAZO}
