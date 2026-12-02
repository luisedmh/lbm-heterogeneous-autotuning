# ==============================================================================
# config/cpu.mk - Solo CPU (sin CUDA), un proceso, OpenMP
#
# Sirve para dos cosas:
#   1. Compilar y probar en cualquier maquina, aunque no tenga GPU.
#   2. Validar el reparto por filas sin GPU: la parte "acelerador" del reparto
#      se ejecuta con la plataforma CPU_SIMD y la parte "CPU" con CPU_SISD.
#      Son dos plataformas DISTINTAS de OpenLB dentro del mismo proceso, igual
#      que GPU_CUDA + CPU_SISD en la configuracion gpu_hetero. Si los
#      resultados fisicos coinciden con los de un unico bloque, el mecanismo
#      de reparto (cortar + asignar plataforma + intercambiar fronteras) esta
#      bien.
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

# Plataformas que se compilan dentro del ejecutable. CPU_SISD = CPU "normal",
# CPU_SIMD = CPU vectorizada (AVX2/AVX-512). Cada bloque usa una de ellas.
PLATFORMS := CPU_SISD CPU_SIMD

# Nuestro caso de estudio es FP64
FLOATING_POINT_TYPE := double

# zlib y tinyxml2 se compilan desde $(OLB_ROOT)/external
USE_EMBEDDED_DEPENDENCIES := ON
