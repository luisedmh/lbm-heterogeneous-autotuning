# Comparativa con FluidX3D

[FluidX3D](https://github.com/ProjectPhysX/FluidX3D) es un motor LBM para GPU (OpenCL). Se usa como
referencia de rendimiento de un solver **solo GPU**. FluidX3D trabaja en FP32 (o FP16 comprimido) y no
tiene FP64, así que esta comparativa es solo de la parte GPU en FP32.

FluidX3D está en `external/FluidX3D` como submódulo git, en el commit `9f3a995` y **sin modificar**.
Aquí solo guardamos los dos ficheros de FluidX3D que hay que cambiar para reproducir nuestro caso.

## Ficheros

| Fichero | Qué cambia respecto a FluidX3D `9f3a995` |
|---|---|
| `defines.hpp` | Activa `D2Q9` (2D) en lugar de `D3Q19`. Desactiva `FP16S` (compresión FP16, que daría ventaja artificial) y `BENCHMARK`. Activa `EQUILIBRIUM_BOUNDARIES` (entrada/salida del canal). |
| `setup.cpp` | Desactiva el *setup* de benchmark y activa la calle de vórtices de Kármán 2D con **nuestro caso exacto**: malla 1000×1000, cilindro de radio 100 en (NX/4, NY/2), flujo en x con u = 0.1, Re = 250, 3000 pasos. |
| `setup_R44.cpp` | Versión anterior del mismo *setup*, con la geometría original de FluidX3D escalada con `R = 44` (704×1408 ≈ 991 000 nodos, casi el millón de nuestro caso). Es la que describe `docs/tfg/README_TFG.md`, sección 1. |

Los dos `setup` son el `src/setup.cpp` completo de FluidX3D con esos cambios. Se comprobó con `diff`
contra el commit del submódulo que no hay más diferencias.

## Cómo reproducirlo

```bash
git submodule update --init external/FluidX3D          # una vez
cp comparativas/fluidx3d/defines.hpp comparativas/fluidx3d/setup.cpp external/FluidX3D/src/
cd external/FluidX3D
./make.sh 0          # compila y ejecuta en el dispositivo OpenCL 0 (la GPU)
```

Para la versión `R = 44`, copia `setup_R44.cpp` como `external/FluidX3D/src/setup.cpp`.

Copiar estos ficheros deja el submódulo "modificado", pero `.gitmodules` tiene `ignore = dirty` para que
no aparezca en el `git status` del TFG. Para dejar FluidX3D como estaba:
`git -C external/FluidX3D checkout -- src/`.
