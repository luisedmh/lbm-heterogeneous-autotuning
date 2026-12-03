# ==============================================================================
# config/cpu.mk - Solo CPU (sin CUDA), un proceso, OpenMP
#
# Sirve para dos cosas:
#   1. Compilar y probar en cualquier maquina, aunque no tenga GPU.
#   2. Validar el reparto por filas sin GPU: los dos bloques (el que en la
#      configuracion gpu_hetero iria a la GPU y el de la CPU) se calculan con
#      CPU_SISD. Si la solucion coincide con la de un unico bloque, cortar en
#      dos bloques + intercambiar la frontera entre ellos funciona.
#      (Mezclar CPU_SISD y CPU_SIMD en un mismo proceso NO es posible en
#      OpenLB 1.9: ver el comentario en include/rowSplitMesh2D.h.)
#
# Es el equivalente a un config.mk de OpenLB (mismas variables).
# ==============================================================================

# OpenLB 1.9 necesita GCC >= 13 (con g++ 11 falla al compilar). Si existe
# g++-13 en el sistema lo usamos; si no, el g++ por defecto.
CXX := $(shell command -v g++-13 >/dev/null 2>&1 && echo g++-13 || echo g++)
CC  := $(shell command -v gcc-13 >/dev/null 2>&1 && echo gcc-13 || echo gcc)

CXXFLAGS := -O3 -Wall -march=native -mtune=native
CXXFLAGS += -std=c++20

LDFLAGS :=

# OMP: un solo proceso, los bloques de CPU se reparten entre hilos OpenMP
# (equivalente a nuestro codigo CUDA+OpenMP, que tambien es un solo proceso).
PARALLEL_MODE := OMP
OMPFLAGS      := -fopenmp

# Plataformas que se compilan dentro del ejecutable. CPU_SISD = CPU "normal"
# (un nodo detras de otro, repartidos entre hilos OpenMP). Es la misma que usa
# la parte de CPU en gpu_hetero.mk.
PLATFORMS := CPU_SISD

# Nuestro caso de estudio es FP64
FLOATING_POINT_TYPE := double

# zlib y tinyxml2 se compilan desde $(OLB_ROOT)/external
USE_EMBEDDED_DEPENDENCIES := ON
