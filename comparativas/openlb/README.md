# Reparto CPU/GPU por filas en OpenLB

Esta carpeta lleva la idea del TFG (repartir las filas del dominio entre la GPU y la CPU) a
[OpenLB 1.9](https://gitlab.com/openlb/release), un motor LBM establecido, **sin modificar ningún
fichero de OpenLB**. Nuestro código solo usa su API pública y se compila contra el submódulo
`external/OpenLB` (OpenLB 1.9, commit `339610b`).

## Estructura

```
comparativas/openlb/
├── openlb.mk                  # lógica de compilación común (localiza OpenLB, carga CONFIG, core propio)
├── config/
│   ├── cpu.mk                 # solo CPU (CPU_SISD + OpenMP), sirve en cualquier máquina
│   └── gpu_hetero.mk          # CPU_SISD + GPU_CUDA en un mismo proceso (g++ + nvcc, "mixed")
├── include/
│   └── rowSplitMesh2D.h       # NUESTRA IDEA: malla cortada por filas + plataforma por bloque
└── cavity2dHetero/
    ├── Makefile
    └── cavity2dHetero.cpp     # cavity2d de OpenLB + reparto por filas + huella numérica
```

## Qué cambia respecto a OpenLB original

| | OpenLB (cavity2d original) | Nosotros (cavity2dHetero) |
|---|---|---|
| Corte del dominio (Paso 3) | `Mesh(cuboid, deltaX, nProcesos)`: tantos cuboides como procesos MPI | `tfg::createRowSplitMesh`: 1 o 2 cuboides cortados por filas (`splitFractional`) |
| Quién calcula cada cuboide | `HeuristicLoadBalancer`: reparte entre procesos, **no asigna plataforma** | `LoadBalancer` con tablas hechas a mano: bloque 0 → GPU, bloque 1 → CPU |
| Plataforma | la de por defecto para todos (todo GPU o todo CPU) | por bloque |
| Fracción GPU/CPU | no existe | parámetro `GPU_ROW_FRACTION` (en el siguiente paso, medida) |
| Física (Pasos 5–8) | — | sin cambios |

El balanceador heterogéneo oficial de OpenLB (`HeterogeneousLoadBalancer`) solo existe en 3D, usa
varios procesos MPI y una fracción fija.

## Compilar

Por defecto se usa el submódulo `external/OpenLB` (descárgalo una vez con
`git submodule update --init external/OpenLB`). Para usar otra copia: `make OLB_ROOT=/ruta/a/openlb`.

```bash
cd comparativas/openlb/cavity2dHetero
make info                    # muestra qué OpenLB, compilador y plataformas se van a usar
make                         # CONFIG=cpu (por defecto)
make clean && make CONFIG=gpu_hetero   # CPU + GPU (al cambiar de CONFIG, siempre make clean)
```

Requisitos:

- `g++-13` (OpenLB 1.9 no compila con g++ 11). Si existe `g++-13`, se usa solo.
- Para `gpu_hetero`: `nvcc` en el `PATH`. nvcc tiene que aceptar g++ 13 como compilador de host,
  así que hace falta un CUDA reciente (12.4 o superior). La arquitectura de la GPU se detecta con
  `nvidia-smi`; si no, se puede forzar: `make CONFIG=gpu_hetero CUDA_ARCH=86`.

## Ejecutar

```bash
./cavity2dHetero                              # GPU_ROW_FRACTION = 1.0: un solo bloque (como el original)
./cavity2dHetero --GPU_ROW_FRACTION 0.66      # 66 % de las filas en la GPU, 34 % en la CPU
./cavity2dHetero --GPU_ROW_FRACTION 0.66 --MAX_PHYS_T 3   # simulación corta (3 s físicos)
```

Cualquier parámetro del caso se puede cambiar con `--NOMBRE valor` (`./cavity2dHetero --help` los
lista). Al arrancar se imprime el reparto real:

```
[RowSplit] bloques=2; filas totales=129
[RowSplit]   bloque 0: plataforma=GPU_CUDA; filas 0..84 (85, 65.8915 %); nodos=129x85
[RowSplit]   bloque 1: plataforma=CPU_SISD; filas 85..128 (44, 34.1085 %); nodos=129x44
```

y, al terminar, una huella numérica del resultado y el rendimiento que mide OpenLB:

```
[Checksum] u_L2=0.1595411772045807; p_L2=0.02333597176542663; u_max=0.8813764827281801
[Timer] done; steps=3840; wall=2.61s; 24.5 MLUPs
```

## Validación hecha

**Solo CPU (`CONFIG=cpu`, 2 hilos, `--MAX_PHYS_T 3`, 3840 pasos).** Fracciones 1.0, 0.0, 0.5, 0.66,
0.9 y 0.02 (un bloque de solo 3 filas):

- `u_L2 = 0.1595411772045807` en todos los casos (las 16 cifras iguales).
- `p_L2` y `u_max` cambian en las 2–3 últimas cifras (< 1e-13 relativo). Lo mismo pasa entre dos
  ejecuciones idénticas con un solo bloque: la colisión `ConstRhoBGK` del cavity2d usa la densidad
  media, que OpenLB suma en paralelo en un orden no fijo. No lo causa el reparto.
- Ejecución completa (30 s físicos, 38 400 pasos), 1.0 frente a 0.66: `u_L2` = 0.2777508602503192 /
  0.2777508602503189, `p_L2` = 0.04021600092373327 / 0.04021600092373124.

Conclusión: cortar por filas e intercambiar la frontera entre bloques no cambia la solución.

**CPU + GPU (`CONFIG=gpu_hetero`).** Compilado y enlazado sin errores con g++ 13 + CUDA 13.0 en una
máquina sin GPU. Al ejecutar con `--GPU_ROW_FRACTION 0.66`, OpenLB intenta crear el bloque 0 en la GPU
(`Load balancer requested GPU processing for cuboid 0 but no CUDA device was found`). Eso confirma que
el plan llega al `SuperLattice` con la plataforma correcta. **Falta ejecutarlo en una máquina con GPU.**

## Limitaciones conocidas

- **Un solo proceso** (sin `mpirun`). Los dos bloques viven en el mismo proceso: OpenLB lanza el
  trabajo del bloque de la GPU de forma asíncrona y después la CPU calcula el suyo con OpenMP (por eso
  el bloque de la GPU es el 0). Falta medir que de verdad se solapan.
- **No se pueden mezclar `CPU_SISD` y `CPU_SIMD`** en el mismo proceso. OpenLB 1.9 solo sabe copiar
  fronteras entre plataformas distintas si una es GPU (`HeterogeneousCopyTask`). Entre dos CPU
  distintas usa `HomogeneousCopyTask`, que supone la misma plataforma, y da *segmentation fault*.
  `createRowSplitMesh` lo detecta y avisa.
- La lista de ficheros de `libolbcore.a` en `openlb.mk` está copiada del `Makefile` de OpenLB 1.9. Si
  cambias de versión de OpenLB, revísala.

## Licencia

`cavity2dHetero.cpp` deriva de un ejemplo de OpenLB y mantiene su licencia (GPL v2 o posterior).
