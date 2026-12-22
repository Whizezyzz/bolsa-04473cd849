"""Panel de bolsa: descarga precios, aplica reglas fijas y mide si han servido.

Uso:  python analiza.py          datos reales (Yahoo Finance)
      python analiza.py --demo   datos inventados, solo para probar
"""
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd

import modelo
import pronostico

COMISION = 0.0025 * 1.16 * 2   # GBM 0.25% + IVA, compra y venta. Ajusta si cambia.
PLAZO = 20                     # sesiones hacia adelante para evaluar (cerca de 1 mes)
FAV, MIX, DEB = "Favorable", "Mixta", "Débil"


def descarga(claves):
    import yfinance as yf
    df = yf.download(claves, period="10y", auto_adjust=True, progress=False)
    px = df["Close"]
    for c in claves:           # Yahoo a veces omite una emisora: se reintenta
        for _ in range(3):
            if c in px and px[c].notna().sum() > 260:
                break
            time.sleep(5)
            uno = yf.download([c], period="10y", auto_adjust=True, progress=False)["Close"]
            if len(uno):
                px = px.drop(columns=c, errors="ignore").join(uno[[c]], how="outer")
    # Si se corre antes del cierre, el último precio es parcial: se descarta.
    ahora = pd.Timestamp.now(tz="America/Mexico_City")
    if len(px) and px.index[-1].date() == ahora.date() and ahora.hour < 15:
        px = px.iloc[:-1]
    return px


def demo(claves):
    import random
    r = random.Random(7)
    dias = pd.bdate_range(end="2026-12-18", periods=2520)
    out = {}
    for c in claves:
        p, xs, mu, s = r.uniform(10, 200), [], r.uniform(-.0004, .0008), r.uniform(.008, .025)
        for _ in dias:
            p *= 1 + r.gauss(mu, s)
            xs.append(p)
        out[c] = xs
    return pd.DataFrame(out, index=dias)


def rsi(p, n=14):
    d = p.diff()
    sube = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    baja = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return 100 * sube / (sube + baja)


def estados(p):
    """Clasifica cada día usando solo datos disponibles hasta ese día."""
    m50, m200 = p.rolling(50).mean(), p.rolling(200).mean()
    puntos = (p > m50).astype(int) + (m50 > m200).astype(int) + (p > p.shift(63)).astype(int)
    e = puntos.map({3: FAV, 2: MIX, 1: MIX, 0: DEB})
    return e.where(m200.notna())


def analiza(p, ultima):
    p = p.dropna()
    if len(p) < 260:
        return None
    p = p[p.index > p.index[-1] - pd.DateOffset(years=5)]
    r = p.pct_change().dropna()
    e = estados(p)
    hoy = e.iloc[-1]
    # Se compra al cierre SIGUIENTE a la señal, para no hacer trampa con el futuro.
    neto = p.shift(-1 - PLAZO) / p.shift(-1) - 1 - COMISION
    base = neto[e.notna()].dropna()
    igual = neto[e == hoy].dropna()
    f = {
        "precio": p.iloc[-1], "fecha": p.index[-1], "estado": hoy,
        "dia": r.iloc[-1], "mes": p.iloc[-1] / p.iloc[-22] - 1, "anio": p.iloc[-1] / p.iloc[-253] - 1,
        "rsi": rsi(p).iloc[-1], "mal_dia": r.tail(252).quantile(.05),
        "caida": p.iloc[-1] / p.tail(252).max() - 1,
        "m50": p.tail(50).mean(), "m200": p.tail(200).mean(),
        "max": p.tail(252).max(), "min": p.tail(252).min(),
        "serie": [round(float(x), 4) for x in p.tail(252)], "fechas": [f"{d:%Y-%m-%d}" for d in p.tail(252).index],
        "n": len(igual) // PLAZO,
        "gana": (igual > 0).mean() if len(igual) else float("nan"),
        "prom": igual.mean(), "base": base.mean(),
    }
    av = []
    if f["rsi"] > 70: av.append("subió muy rápido")
    if f["rsi"] < 30: av.append("cayó muy rápido")
    if f["mal_dia"] < -.03: av.append("muy volátil")
    if (r.tail(60) == 0).mean() > .2: av.append("se opera poco")
    if (ultima - p.index[-1]).days > 4: av.append("precio atrasado")
    f["avisos"] = ", ".join(av)
    if f["n"] < 5 or pd.isna(f["prom"]):
        f["prueba"] = "Pocos casos"
    elif f["prom"] > f["base"] and f["prom"] > 0:
        f["prueba"] = "Con ventaja"
    else:
        f["prueba"] = "Sin ventaja"
    return f


def limpia(v):
    if isinstance(v, (str, bool)): return v
    if isinstance(v, dict): return {k: limpia(x) for k, x in v.items()}
    if isinstance(v, list): return [limpia(x) for x in v]
    return None if pd.isna(v) else round(float(v), 5)


def escribe(res, faltan, ultima, es_demo, prueba):
    datos = {
        "demo": es_demo, "sesion": f"{ultima:%Y-%m-%d}",
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "revision": {"corto": modelo.revision(ultima, "W"), "medio": modelo.revision(ultima, "M")},
        "pronostico": limpia(prueba), "proxima": f"{modelo.siguiente(ultima):%Y-%m-%d}", "comision": COMISION, "plazo": PLAZO, "faltan": faltan,
        "emisoras": [{"clave": c.removesuffix(".MX"), "nombre": n, "tipo": t,
                      **{k: (v if k in ("serie", "fechas") else limpia(v)) for k, v in f.items() if k != "fecha"}}
                     for c, n, t, f in res],
    }
    with open("sitio/datos.json", "w", encoding="utf-8") as h:
        json.dump(datos, h, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def main():
    es_demo = "--demo" in sys.argv
    em = pd.read_csv("emisoras.csv")
    if es_demo:
        em["nombre"] = [f"Ejemplo {i + 1}" for i in range(len(em))]
        em["clave"] = [f"EJ{i + 1}" for i in range(len(em))]
    px = (demo if es_demo else descarga)(list(em.clave)).dropna(how="all")
    if px.empty:
        sys.exit("No se descargaron precios; se conserva el panel anterior.")
    ultima = px.index[-1]
    res, faltan = [], []
    for c, n, t in zip(em.clave, em.nombre, em.tipo):
        f = analiza(px[c], ultima) if c in px else None
        res.append((c, n, t, f)) if f else faltan.append(c)
    mod = modelo.corre({c: px[c] for c, *_ in res})
    for c, _, _, f in res:
        f["mod"] = mod.get(c, {})
    try:
        por, prueba = pronostico.corre({c: px[c] for c, *_ in res})
    except Exception as e:     # si falla, el resto del panel se publica igual
        print("Sin pronóstico:", repr(e))
        por, prueba = {}, {}
    for c, _, _, f in res:
        f["pron"] = por.get(c, {})
    if len(res) < len(em) / 2:
        sys.exit(f"Faltan demasiadas emisoras ({', '.join(faltan)}); se conserva el panel anterior.")
    escribe(res, faltan, ultima, es_demo, prueba)
    print(f"Listo: {len(res)} emisoras. Sin datos: {faltan or 'ninguna'}")


if __name__ == "__main__":
    main()
