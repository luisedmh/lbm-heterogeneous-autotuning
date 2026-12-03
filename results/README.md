# Resultados

| Carpeta | Qué contiene | ¿En git? |
|---|---|---|
| `benchmarks/<AAAA-MM-DD>/` | Medidas del heterogéneo estático (`scripts/benchmark.py`): un CSV con una fila por ejecución y un JSON con la máquina y el comando exacto. Ver `docs/BENCHMARK.md`. | Sí |
| `rebalanceo/` | Registro paso a paso del reparto (`step`, `ny_gpu` y tiempo por fila de GPU y CPU) de una ejecución de `lbm_heterogeneo_dinamico.cu` (arranca en `ny_gpu = 500` y converge solo) y otra de `lbm_heterogeneo_auto.cu`, del 22-09-2026. Son los registros que cita `docs/tfg/README_TFG.md`; antes estaban en las carpetas antiguas `TFG/04_*` y `TFG/05_*`. | Sí |
| `run/` | Carpeta de trabajo de `make run` y `benchmark.py`: volcados `f_final*.bin`, `rebalanceo_log.csv` de la última ejecución, logs. | No (se regenera) |
| `phase1/`, `phase2/`, `phase5_3d/` | VTK de las fases del proyecto de verano (`make -C src/fases run`). | No (se regenera) |

Máquina de todas las medidas guardadas: PC-Casa, AMD Ryzen 5 7600X (6 núcleos / 12 hilos) y NVIDIA
GeForce RTX 3060 Ti (8 GB). El detalle de cada medida está en su JSON.
