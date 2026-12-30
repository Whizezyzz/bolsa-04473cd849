# Origen de estas skills

- Paquete: **Day Trader skill 2.0.0**, de Jake Schincariol. Licencia MIT (`DAY-TRADER-SKILL-LICENSE.txt`).
- Fuente: https://github.com/Jakeschincariol/day-trader-skill, commit `3d0f4ef` (20 oct 2026).
- Instaladas sin cambios: 10 de 11 carpetas `trader-*`. No se copiaron las pruebas del autor.
- **No instalada: `trader-broker`.** Sirve para mandar órdenes a una casa de bolsa y este proyecto no opera ni conecta cuentas.

## Límites para este proyecto

- Los programas están hechos para acciones de Estados Unidos: horario y festivos de Nueva York, y cambian el punto
  de la clave por un guion, así que `WALMEX.MX` no funciona directo.
- `trader-entry`, `trader-exit` y `trader-timemachine` usan barras de 5 minutos. El panel solo tiene cierres diarios.
- El panel no ejecuta estos archivos. `tecnicas.py` contiene la adaptación a cierres diarios.
