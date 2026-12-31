"""Pronóstico a 1 y 21 sesiones, con su acierto medido fuera de muestra.

Rango         GJR-GARCH(1,1) con t de Student + simulación histórica filtrada.
Probabilidad  Promedio simple de 5 modelos: logística, bosque aleatorio, árboles potenciados,
              red neuronal y momentum. No se eligen pesos ni ganador mirando los resultados.
Consenso      Solo pronostica cuando los 5 coinciden.
Prueba        Reentrenamiento anual: cada año se pronostica solo con datos anteriores.
"""
import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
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


MODELOS = {
    "Logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=500)),
    "Bosque aleatorio": lambda: RandomForestClassifier(200, max_depth=5, min_samples_leaf=100, max_features=.4, n_jobs=-1, random_state=1),
    "Árboles potenciados": lambda: HistGradientBoostingClassifier(max_iter=80, learning_rate=.04, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=10, random_state=1),
    "Red neuronal": lambda: make_pipeline(StandardScaler(), MLPClassifier((16, 8), alpha=1., learning_rate_init=.002, early_stopping=True, max_iter=60, random_state=1)),
}
NUEVA, CONSENSO = "Combinación de los 5", "Consenso (los 5 coinciden)"


def predice(A, b, B):
    """Probabilidad de subir según cada modelo."""
    q = {k: f().fit(A, b).predict_proba(B)[:, 1] for k, f in MODELOS.items()}
    sube = A["r252"] > 0       # momentum: frecuencia histórica de alza según el signo a 12 meses
    q["Momentum 12 meses"] = np.where(B["r252"] > 0, b[sube].mean(), b[~sube].mean())
    return pd.DataFrame(q, index=B.index)


def direccion(px):
    X, lp, out = variables(px), np.log(px), {}
    hoy = X[X.index.get_level_values(0) == px.index[-1]]
    pruebas = (len(MODELOS) + 3) * len(PLAZOS)
    for k, n in PLAZOS.items():
        fut = (lp.shift(-n) - lp).stack().dropna()
        y = (fut > 0).astype(int)
        i = X.index.intersection(y.index)
        A, b, d = X.loc[i], y.loc[i], i.get_level_values(0)
        Q, base = [], []
        for a in sorted(set(d.year))[3:]:
            ini = d[d.year == a].min()
            limite = px.index[max(px.index.get_loc(ini) - n, 0)]   # sin traslape con el futuro
            tr, te = d <= limite, d.year == a
            if tr.sum() < 1000:
                continue
            Q.append(predice(A[tr], b[tr], A[te]))
            base.append(pd.Series(int(b[tr].mean() > .5), index=A[te].index))
        Q, base = pd.concat(Q), pd.concat(base)
        real, dias, sube = b.loc[Q.index], Q.index.get_level_values(0), Q > .5
        gana_base = (base == real).astype(float)

        def nota(nombre, pred, usa=None):
            usa = pd.Series(True, index=Q.index) if usa is None else usa
            ac = (pred == real).astype(float)
            dif = (ac - gana_base).where(usa, 0).groupby(dias).mean()
            if usa.sum() < 200:
                return {"nombre": nombre, "acierto": None, "base": None, "usa": usa.mean(), "util": False}
            pv = modelo.p_valor(dif, 21) if dif.abs().sum() else 1.0
            return {"nombre": nombre, "acierto": ac[usa].mean(), "base": gana_base[usa].mean(), "usa": usa.mean(),
                    "util": bool(pv < .05 / pruebas and ac[usa].mean() > gana_base[usa].mean())}

        def anual(pred):
            """Resultado al año de seguir la señal cada día: comprada si dice que sube y, si no, en CETES. Con comisiones."""
            pos = pred.astype(float).unstack()
            g = (np.exp(fut.loc[Q.index]) - 1).unstack()
            rf = modelo.cetes_diario(pos.index)
            x = pos * g + (1 - pos).mul(rf, axis=0) - pos.diff().abs().fillna(0) * modelo.COSTO
            return float(x.mean(axis=1).mean() * modelo.ANIO), float(g.mean(axis=1).mean() * modelo.ANIO)

        media, votos = Q.mean(axis=1), sube.sum(axis=1)
        tabla = [nota(c, sube[c].astype(int)) for c in Q]
        tabla += [nota(NUEVA, (media > .5).astype(int)),
                  nota(CONSENSO, (votos == Q.shape[1]).astype(int), votos.isin([0, Q.shape[1]]))]
        if n == 1:
            for t, s in zip(tabla, [*(sube[c] for c in Q), media > .5]):
                t["neto"], t["todas"] = anual(s)
        H = predice(A, b, hoy)
        em = hoy.index.get_level_values(1)
        out[k] = {"tabla": tabla, "n": len(Q), "desde": int(dias.min().year), "pruebas": pruebas,
                  "prob": dict(zip(em, H.mean(axis=1))), "votos": dict(zip(em, (H > .5).sum(axis=1)))}
    return out


def corre(series):
    rng = np.random.default_rng(12345)
    s = {c: p.dropna() for c, p in series.items() if p.notna().sum() > 1000}
    D, R = direccion(pd.DataFrame(s).ffill(limit=3)), {c: rangos(p, rng) for c, p in s.items()}
    por = {c: {k: {"prob": D[k]["prob"].get(c), "votos": D[k]["votos"].get(c), "lo": R[c][k]["lo"], "hi": R[c][k]["hi"]} for k in PLAZOS} for c in s}
    res = {k: {**{x: D[k][x] for x in ("tabla", "n", "desde", "pruebas")},
               "cobertura": float(np.mean(sum((R[c][k]["ok"] for c in s), [])))} for k in PLAZOS}
    return por, res
