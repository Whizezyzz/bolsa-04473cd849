# Panel

Se actualiza de lunes a viernes, cerca de las 16:17 (GitHub puede atrasarlo). La página está en `sitio/`.

## Ponerlo en marcha
1. Crea un repositorio **Public** con el mismo nombre de esta carpeta y sube todo, incluida `.github`.
2. En **Settings > Pages > Source** elige **GitHub Actions**.
3. En **Actions > Actualizar panel** pulsa **Run workflow**. Al terminar, muestra el enlace.

`modelo.py` calcula Recomendadas, `pronostico.py` calcula Pronóstico y `tecnicas.py` calcula los patrones y escenarios de Emisoras (adaptados de la skill en `.claude/skills/`, ver `ORIGEN.md`). Actualiza en `modelo.py` la tasa de CETES cada año.

Para cambiar emisoras edita `emisoras.csv` (claves de Yahoo Finance; las mexicanas terminan en `.MX`).
El sitio es visible para quien tenga el enlace: no subas saldos, contraseñas ni datos personales.
