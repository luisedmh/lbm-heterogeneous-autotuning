# LBM heterogéneo CPU+GPU con reparto automático

Trabajo de Fin de Grado. Simulador Lattice Boltzmann (D2Q9, calle de vórtices de Kármán) que reparte
las filas del dominio entre la GPU (CUDA) y la CPU (OpenMP) según lo que **mide** de cada dispositivo,
y comparación con dos motores LBM establecidos: FluidX3D y OpenLB.

![Demostración del Solver LBM 2D](docs/media/gif_readme.gif)

## Estructura

```
.
├── Makefile                 compila y ejecuta los solvers de src/gpu y src/hetero  (make run N=...)
├── src/
│   ├── gpu/                 solo GPU: versión original (2 kernels) y fusionada
│   ├── hetero/              CPU+GPU: reparto fijo (v2), dinámico, automático y estático instrumentado
│   └── fases/               proyecto de verano: de secuencial a CUDA 3D, con su propio Makefile
├── comparativas/
│   ├── fluidx3d/            nuestra configuración de FluidX3D para el mismo caso
│   └── openlb/              nuestro reparto por filas aplicado a OpenLB (sin modificar OpenLB)
├── external/                código de terceros SIN modificar (submódulos git)
│   ├── FluidX3D/            FluidX3D, commit 9f3a995
│   └── OpenLB/              OpenLB 1.9, commit 339610b
├── scripts/                 benchmark.py (medidas), analyze.py (resumen), dashboard.py (panel web)
├── tools/                   compara_resultados.py (validación celda a celda)
├── results/                 medidas guardadas (ver results/README.md)
└── docs/
    ├── tfg/                 memoria técnica del trabajo (README_TFG.md) y resultados
    ├── BENCHMARK.md         cómo se miden los MLUPS de cada dispositivo
    └── media/
```

## Puesta en marcha

```bash
git clone --recurse-submodules git@github.com:luisedmh/lbm-heterogeneous-autotuning.git TFG
cd TFG
# si ya estaba clonado sin submódulos:
git submodule update --init

python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
```

Requisitos: `nvcc` (CUDA) y `g++` con OpenMP para los solvers propios; `g++-13` para OpenLB 1.9; Python 3
para los scripts.

## Uso rápido

```bash
make list                                     # solvers disponibles
make run N=lbm_heterogeneo_auto.cu            # FP64 (por defecto)
make run N=lbm_gpu_fused.cu PRECISION=fp32    # FP32

python3 scripts/benchmark.py --precision fp64 # barrido de repartos, guarda en results/benchmarks/
python3 scripts/analyze.py                    # resumen en terminal
streamlit run scripts/dashboard.py            # panel web

make -C src/fases run                         # fases del proyecto de verano
```

Comparativas: `comparativas/fluidx3d/README.md` y `comparativas/openlb/README.md`.
Todas las órdenes del trabajo, en orden: `docs/tfg/Ejecuciones.txt`.

## Documentación

- `docs/tfg/README_TFG.md`: la historia completa del trabajo, etapa por etapa, con su validación.
- `docs/tfg/RESULTADOS_HETEROGENEOS.md`: resultados numéricos y errores encontrados y corregidos.
- `docs/BENCHMARK.md`: metodología de medida.
- `comparativas/openlb/README.md`: cómo se lleva el reparto por filas a OpenLB y su validación.
