# ==============================================================================
# config/gpu_hetero.mk - CPU + GPU (CUDA) en el MISMO proceso, OpenMP, FP64
#
# Basada en las configuraciones oficiales de OpenLB:
#   $(OLB_ROOT)/config/gpu_only_mixed.mk   (g++ para la CPU, nvcc para la GPU)
#   $(OLB_ROOT)/config/gpu_hybrid_mixed.mk (CPU_SISD + GPU_CUDA en un binario)
# con una diferencia: aqui NO usamos MPI. Un solo proceso tiene a la vez
# bloques en la GPU y bloques en la CPU (OpenLB lo admite: ver
# $(OLB_ROOT)/src/core/initialize.h, caso PARALLEL_MODE_OMP + PLATFORM_GPU_CUDA).
#
# Modo "mixed": OpenLB compila nuestro .cpp con g++ y, aparte, genera un
# build/olbcuda.cu con solo las piezas de GPU que hacen falta y lo compila con
# nvcc en libolbcuda.so (ver $(OLB_ROOT)/default.mixed.mk).
# ==============================================================================

# Carpeta de instalacion de CUDA, deducida de donde esta nvcc:
# /usr/local/cuda/bin/nvcc -> CUDA_HOME = /usr/local/cuda
CUDA_HOME := $(abspath $(dir $(shell command -v nvcc 2>/dev/null))/..)

# Compilador de la parte de CPU: OpenLB 1.9 necesita GCC >= 13
CXX := $(shell command -v g++-13 >/dev/null 2>&1 && echo g++-13 || echo g++)
CC  := $(shell command -v gcc-13 >/dev/null 2>&1 && echo gcc-13 || echo gcc)

CXXFLAGS := -O3 -Wall -march=native -mtune=native
CXXFLAGS += -std=c++20
# -fopenmp va aqui (y no en OMPFLAGS) porque OMPFLAGS tambien se le pasa a nvcc
# al compilar build/olbcuda.cu, y nvcc no entiende -fopenmp. Es exactamente lo
# que hace la configuracion oficial gpu_hybrid_mixed.mk.
CXXFLAGS += -fopenmp
# Nuestro .cpp tambien se compila con g++ y, con GPU_CUDA activado, incluye
# cabeceras de CUDA (cuda_runtime_api.h). Si CUDA esta en /usr/local/cuda,
# g++ no las encuentra solo.
CXXFLAGS += -I$(CUDA_HOME)/include

LDFLAGS :=

PARALLEL_MODE := OMP
OMPFLAGS      :=

# CPU_SISD para los bloques de CPU (con OpenMP), GPU_CUDA para los de GPU
PLATFORMS := CPU_SISD GPU_CUDA

FLOATING_POINT_TYPE := double

# --- Parte CUDA ----------------------------------------------------------------
CUDA_CXX := nvcc
# -ccbin: compilador de C++ que usa nvcc por debajo. Tiene que ser el mismo
# g++ >= 13 de arriba (con el g++ 11 por defecto OpenLB no compila).
CUDA_CXXFLAGS := -O3 -std=c++20 -ccbin $(CXX)

# Librerias de CUDA (libcudart, libcuda...): en $(CUDA_HOME)/lib64
CUDA_LDFLAGS := -L$(CUDA_HOME)/lib64
# libcuda (la del driver) a veces solo existe como libcuda.so.1 en el sistema;
# la version "stub" de CUDA sirve para enlazar (al ejecutar se usa la real).
CUDA_LDFLAGS += -L$(CUDA_HOME)/lib64/stubs
CUDA_LDFLAGS += -fopenmp
# libolbcuda.so se genera junto al ejecutable: rpath=$ORIGIN para que el
# ejecutable la encuentre sin tener que exportar LD_LIBRARY_PATH.
CUDA_LDFLAGS += -Wl,-rpath,'$$ORIGIN'

# Arquitectura de la GPU (compute capability sin el punto: 8.6 -> 86).
# Se detecta con nvidia-smi; si falla, 86 (RTX 30xx). Se puede forzar:
#     make CONFIG=gpu_hetero CUDA_ARCH=89
CUDA_ARCH ?= $(or $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. '),86)

USE_EMBEDDED_DEPENDENCIES := ON
