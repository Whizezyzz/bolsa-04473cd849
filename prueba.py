"""Prueba de confiabilidad de la descarga. Escribe prueba.json."""
import json
import time

import pandas as pd

import datos

claves, dia, out = list(pd.read_csv("emisoras.csv").clave), datos.esperada(), {}
for nombre, via, n in (("yfinance", datos.via_yfinance, 60), ("directa", datos.via_directa, 20)):
    r = []
    for _ in range(n):
        try:
            r.append(len(datos.al_dia(via(claves), claves, dia)))
        except Exception as e:
            print(repr(e))
            r.append(0)
        time.sleep(3)
    out[nombre] = {"intentos": n, "completos": sum(x == len(claves) for x in r), "al_80": sum(x >= .8 * len(claves) for x in r), "detalle": r}
    print(nombre, out[nombre])
a, b = datos.via_yfinance(claves), datos.via_directa(claves)
out["diferencia_max_ultimo"] = float((a.loc[dia] / b.loc[dia] - 1).abs().max())
t = [len(datos.al_dia(datos.descarga(claves, espera=5), claves, dia)) for _ in range(10)]
out["combinada"] = {"intentos": 10, "completos": sum(x == len(claves) for x in t)}
out["sesion"] = f"{dia:%Y-%m-%d}"
json.dump(out, open("prueba.json", "w"), indent=1)
print(out)
