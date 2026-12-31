"""Descarga de precios con dos vías, reintentos y validación del cierre esperado."""
import time

import pandas as pd
import requests

import modelo

ZONA = "America/Mexico_City"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36"}


def esperada(ahora=None):
    """Última sesión que ya debería tener cierre publicado (después de las 15:30)."""
    ahora = pd.Timestamp.now(tz=ZONA) if ahora is None else pd.Timestamp(ahora, tz=ZONA)
    d = ahora.normalize().tz_localize(None)
    if ahora.hour * 60 + ahora.minute < 15 * 60 + 30:
        d -= pd.Timedelta(days=1)
    while d.dayofweek > 4 or d in modelo.festivos(d.year):
        d -= pd.Timedelta(days=1)
    return d


def via_yfinance(claves):
    import yfinance as yf
    px = yf.download(claves, period="10y", auto_adjust=True, progress=False)["Close"]
    px.index = pd.DatetimeIndex(px.index).tz_localize(None).normalize()
    return px


def via_directa(claves):
    """Respaldo: consulta el servicio de gráficas de Yahoo sin usar yfinance."""
    out = {}
    for c in claves:
        for host in ("query2", "query1"):
            try:
                j = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{c}",
                                 params={"range": "10y", "interval": "1d"}, headers=UA, timeout=20).json()
                r = j["chart"]["result"][0]
                i = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(ZONA).tz_localize(None).normalize()
                s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=i, dtype=float)
                out[c] = s[~s.index.duplicated(keep="last")]
                break
            except Exception as e:
                print(f"  directa {host} {c}: {type(e).__name__}")
        time.sleep(.3)
    return pd.DataFrame(out)


def poco_operadas(claves, minimo=5e6):
    """Emisoras con menos de 5 millones de pesos operados en un día típico de los últimos 3 meses."""
    import yfinance as yf
    d = yf.download(claves, period="3mo", auto_adjust=False, progress=False)
    v = (d["Close"] * d["Volume"]).median()
    return set(v[v < minimo].index)


def al_dia(px, claves, dia):
    """Emisoras con historia suficiente y con el cierre del día esperado."""
    if dia not in px.index:
        return []
    return [c for c in claves if c in px and px[c].notna().sum() > 260 and pd.notna(px.at[dia, c])]


def descarga(claves, espera=45, vueltas=4):
    """Junta ambas vías hasta tener todas las emisoras al día. Falla si no llega al 80%."""
    dia, px = esperada(), pd.DataFrame()
    for v in range(vueltas):
        for nombre, via in (("yfinance", via_yfinance), ("directa", via_directa)):
            faltan = [c for c in claves if c not in al_dia(px, claves, dia)]
            if not faltan:
                break
            try:
                nuevo = via(faltan)
                nuevo = nuevo[nuevo.index <= dia]          # nunca usa precios parciales de hoy
                bien = al_dia(nuevo, faltan, dia)
                if bien:
                    px = px.drop(columns=bien, errors="ignore").join(nuevo[bien], how="outer")
            except Exception as e:
                print(f"  {nombre}: {type(e).__name__}: {e}")
            print(f"vuelta {v + 1}, {nombre}: {len(al_dia(px, claves, dia))} de {len(claves)} al cierre del {dia:%Y-%m-%d}")
        if len(al_dia(px, claves, dia)) == len(claves):
            break
        if v < vueltas - 1:
            time.sleep(espera)
    if len(al_dia(px, claves, dia)) < .8 * len(claves):
        raise SystemExit(f"Yahoo aún no tiene el cierre del {dia:%Y-%m-%d}. Se conserva la página anterior.")
    return px.sort_index()
