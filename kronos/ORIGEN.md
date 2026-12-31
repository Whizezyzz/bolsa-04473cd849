# Origen de Kronos

- Modelo de IA abierto que pronostica velas de precios. Autores: Shi y colaboradores. Licencia MIT (`LICENSE`).
- Código: https://github.com/shiyu-coder/Kronos, commit `67b630e` (13 abr 2026). La carpeta `model/` está sin cambios.
- Pesos: `NeoQuasar/Kronos-small` y `NeoQuasar/Kronos-Tokenizer-base` en Hugging Face. No se guardan aquí: `kronos_dia.py` los descarga con versión fija y revisa su huella.
- `ia.py` es una adaptación: mismos cálculos que el original, sin repetir el contexto en cada paso.
- No se copiaron `finetune`, `webui` ni los ejemplos.

## Límites

- Se entrenó con precios hasta junio de 2024, así que solo se prueba con fechas posteriores.
- No conoce noticias ni resultados de las empresas. `prueba.json` guarda los aciertos medidos con las 38 emisoras.
