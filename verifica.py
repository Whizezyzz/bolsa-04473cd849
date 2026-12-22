"""python verifica.py falta       -> dice si la página publicada necesita actualizarse
   python verifica.py publicada   -> confirma que la página ya muestra los datos nuevos"""
import json
import os
import sys
import time

import requests

import datos

due, repo = os.environ["GITHUB_REPOSITORY"].split("/")
URL = f"https://{due.lower()}.github.io/{repo}/datos.json"


def leer():
    r = requests.get(URL, params={"t": time.time()}, headers={"Cache-Control": "no-cache"}, timeout=20)
    r.raise_for_status()
    return r.json()


if sys.argv[1] == "falta":
    dia = f"{datos.esperada():%Y-%m-%d}"
    try:
        d = leer()
        falta = d["sesion"] < dia or bool(d["faltan"]) or not d.get("pronostico")
        print(f"Publicado: {d['sesion']}. Esperado: {dia}. Faltan emisoras: {d['faltan']}")
    except Exception as e:
        print("No se pudo leer la página:", repr(e))
        falta = True
    print("Se actualiza." if falta else "Ya está al día.")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"falta={'si' if falta else 'no'}\n")
else:
    mio = json.load(open("sitio/datos.json"))["generado"]
    for _ in range(20):
        try:
            if leer()["generado"] == mio:
                sys.exit(print("La página publicada ya muestra los datos nuevos."))
        except requests.RequestException as e:
            print(type(e).__name__)
        time.sleep(15)
    raise SystemExit("La página no mostró los datos nuevos después de 5 minutos.")
