"""Predicción diaria con Kronos (IA). Escribe sitio/kronos.json; si falla, la página se publica sin ella.

Predicción   cierre de la próxima sesión: promedio de 10 trayectorias, con los parámetros de sus autores.
Combinación  la primera sesión sigue a Kronos y el resto usa las 10,000 réplicas de tecnicas.py, para
             estimar si se tocaría primero la meta o el límite. A un mes Kronos falló más que una
             apuesta simple, por eso no guía el resto (ver kronos/prueba.json).
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

import modelo
import tecnicas

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kronos"))
CONTEXTO, PESOS = 90, os.environ.get("KRONOS_PESOS", "pesos")
ARCHIVOS = {   # versión fija y huella de cada archivo
    ("Kronos-small", "901c26c1332695a2a8f243eb2f37243a37bea320"): {
        "config.json": "5e0f6a605d5f81b5c9b559fe5cf716a1acb041c744e6f41bd05b097b7a685396",
        "model.safetensors": "b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020"},
    ("Kronos-Tokenizer-base", "0e0117387f39004a9016484a186a908917e22426"): {
        "config.json": "2366e7ccfec76cbc19cf3c4c1b9c5d901be336ca1e83f2d2292c9bff381b77a2",
        "model.safetensors": "59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee"}}


def huella(ruta):
    with open(ruta, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def pesos():
    for (repo, version), archivos in ARCHIVOS.items():
        os.makedirs(f"{PESOS}/{repo}", exist_ok=True)
        for nombre, sello in archivos.items():
            ruta = f"{PESOS}/{repo}/{nombre}"
            for i in range(3):
                if os.path.exists(ruta) and huella(ruta) == sello:
                    break
                try:
                    r = requests.get(f"https://huggingface.co/NeoQuasar/{repo}/resolve/{version}/{nombre}", timeout=120)
                    r.raise_for_status()
                    with open(ruta, "wb") as h:
                        h.write(r.content)
                except requests.RequestException as e:
                    print("  pesos:", type(e).__name__)
                    time.sleep(10 * (i + 1))
            else:
                if not os.path.exists(ruta) or huella(ruta) != sello:
                    raise SystemExit(f"No se pudo descargar completo {repo}/{nombre}.")


def velas(claves, sesion):
    """Apertura, máximo, mínimo, cierre, títulos y dinero de cada sesión, hasta la que ya está publicada."""
    import yfinance as yf
    for i in range(3):
        d = yf.download(claves, period="2y", auto_adjust=True, progress=False)
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        d = d[(d.index <= sesion) & (d["Close"].notna().mean(axis=1) > .8)]
        if len(d) >= CONTEXTO and d.index[-1] == sesion:
            break
        time.sleep(30)
    else:
        raise SystemExit("Yahoo no entregó las velas completas.")
    v = d["Volume"].reindex(columns=claves).fillna(0)
    p = [d[k].reindex(columns=claves).ffill(limit=3) for k in ("Open", "High", "Low", "Close")]
    x = np.stack([q.to_numpy() for q in p] + [v.to_numpy(), (v * sum(p) / 4).to_numpy()], -1)
    return x[-CONTEXTO:].transpose(1, 0, 2).astype(np.float32), d.index[-CONTEXTO:], p[3]


def predice(x, dias, futura):
    """Cambio esperado de cada emisora en la próxima sesión."""
    import ia
    import torch
    tok, mod = ia.carga(PESOS)
    m, s = x.mean(1, keepdims=True), x.std(1, keepdims=True) + 1e-5
    sello = lambda q: torch.tensor(np.repeat(np.stack([q.minute, q.hour, q.weekday, q.day, q.month], -1)
                                             .astype(np.float32)[None], len(x), 0))
    y = ia.caminos(tok, mod, torch.tensor((x - m) / s), sello(dias), sello(futura), 1, n=10, T=.6, top_p=.9,
                   gen=torch.Generator().manual_seed(int(dias[-1].strftime("%Y%m%d")))).numpy()[:, :, 0, 3]
    return (y * s[:, :, 3] + m[:, :, 3]).mean(1) / x[:, -1, 3] - 1


def combina(p, cambio, precio):
    """Réplicas de tecnicas.py cuya primera sesión sigue a Kronos."""
    r = np.log(p.dropna()).diff().dropna()
    d, rf = float(tecnicas.distancia(r).iloc[-1]), modelo.cetes_diario(p.index).iloc[-1]
    sim = tecnicas.replica(r.tail(modelo.ANIO).to_numpy(), tecnicas.REPLICAS,
                           np.random.default_rng(tecnicas.SEMILLA), rf) * (1 + cambio) / np.exp(rf)
    metas = []
    for k in tecnicas.METAS[:1]:
        m, l, neto = tecnicas.primero(sim, d, k)
        metas.append({"k": k, "meta": precio * (1 + k * d), "sim": [m.mean(), l.mean()], "neto": neto.mean()})
    bajo, medio, alto = np.quantile(sim, [.05, .5, .95], axis=0) * precio
    return {"manana": precio * (1 + cambio), "limite": precio * (1 - d), "metas": metas,
            "bajo": bajo, "medio": medio, "alto": alto}


def redondea(v):
    if isinstance(v, dict): return {k: redondea(x) for k, x in v.items()}
    if isinstance(v, (list, np.ndarray)): return [redondea(x) for x in v]
    return v if isinstance(v, int) else round(float(v), 5)


def main():
    with open("sitio/datos.json", encoding="utf-8") as h:
        d = json.load(h)
    sesion, em = pd.Timestamp(d["sesion"]), pd.read_csv("emisoras.csv").clave
    precio = {e["clave"]: e["precio"] for e in d["emisoras"]}
    claves = [c for c in em if c.removesuffix(".MX") in precio]
    pesos()
    x, dias, cierres = velas(claves, sesion)
    ok = np.isfinite(x).all((1, 2))
    fechas = [sesion]
    for _ in range(tecnicas.PLAZO):
        fechas.append(modelo.siguiente(fechas[-1]))
    out = {}
    for c, cambio in zip(np.array(claves)[ok], predice(x[ok], dias, pd.DatetimeIndex(fechas[1:2]))):
        k = c.removesuffix(".MX")
        if np.isfinite(cambio) and abs(cambio) < .3 and cierres[c].notna().sum() > modelo.ANIO:
            out[k] = redondea(combina(cierres[c], float(cambio), precio[k]))
    if len(out) < len(claves) / 2:
        raise SystemExit("Kronos dejó fuera demasiadas emisoras.")
    with open("kronos/prueba.json", encoding="utf-8") as h:
        prueba = json.load(h)
    with open("sitio/kronos.json", "w", encoding="utf-8") as h:
        json.dump({"sesion": d["sesion"], "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "fechas": [f"{f:%Y-%m-%d}" for f in fechas[1:]], "prueba": prueba,
                   "replicas": tecnicas.REPLICAS, "plazo": tecnicas.PLAZO, "emisoras": out},
                  h, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    print(f"Kronos: {len(out)} de {len(claves)} emisoras.")


if __name__ == "__main__":
    main()
