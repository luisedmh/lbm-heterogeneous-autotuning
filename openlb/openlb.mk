# ==============================================================================
# openlb.mk - Logica comun para compilar NUESTROS casos contra OpenLB
#
# Idea: OpenLB se usa tal cual, SIN modificar ni un solo fichero suyo. Nuestro
# codigo vive en este repositorio (carpeta openlb/) y solo "apunta" a una copia
# de OpenLB que ya tengas en disco (OLB_ROOT).
#
# Como lo usa un caso (por ejemplo openlb/cavity2dHetero/Makefile):
#
#     EXAMPLE := cavity2dHetero
#     include ../openlb.mk
#
# Variables que puedes cambiar desde la linea de comandos:
#
#     OLB_ROOT=/ruta/a/openlb-1.9   donde esta OpenLB (por defecto, la carpeta
#                                   hermana de este repositorio: ../openlb-1.9)
#     CONFIG=cpu | gpu_hetero       que fichero de openlb/config/ usar
#
# Ejemplos:
#     make                              # CONFIG=cpu
#     make CONFIG=gpu_hetero            # CPU + GPU en el mismo proceso
#     make OLB_ROOT=$$HOME/openlb-1.9    # OpenLB en otra ruta
#
# Si cambias de CONFIG, haz antes 'make clean' (los .o de cada configuracion
# no son compatibles entre si).
# ==============================================================================

# Carpeta donde esta este fichero (openlb/ dentro del repo), en ruta absoluta.
# Se calcula AHORA (:=), antes de incluir nada mas, porque MAKEFILE_LIST cambia
# con cada include.
TFG_OPENLB_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

# --- 1. Donde esta OpenLB -----------------------------------------------------
# Disposicion de carpetas esperada por defecto:
#     HPC/
#     ├── LMB_Autotuning/     <- este repositorio
#     │   └── openlb/         <- TFG_OPENLB_DIR
#     └── openlb-1.9/         <- OLB_ROOT
OLB_ROOT ?= $(abspath $(TFG_OPENLB_DIR)/../../openlb-1.9)

ifeq ($(wildcard $(OLB_ROOT)/src/olb.h),)
$(error No encuentro OpenLB en OLB_ROOT=$(OLB_ROOT). Pasa la ruta correcta: make OLB_ROOT=/ruta/a/openlb-1.9)
endif

# --- 2. Configuracion de compilacion (equivalente al config.mk de OpenLB) ----
# OpenLB lee su configuracion de $(OLB_ROOT)/config.mk. Nosotros NO usamos ese
# fichero: cada configuracion vive en openlb/config/ dentro de nuestro repo,
# asi no tocamos la instalacion de OpenLB y la configuracion queda versionada.
CONFIG ?= cpu

ifeq ($(wildcard $(TFG_OPENLB_DIR)/config/$(CONFIG).mk),)
$(error No existe openlb/config/$(CONFIG).mk. Opciones: $(basename $(notdir $(wildcard $(TFG_OPENLB_DIR)/config/*.mk))))
endif

include $(TFG_OPENLB_DIR)/config/$(CONFIG).mk

# Nuestras cabeceras propias (por ejemplo rowSplitMesh2D.h)
CXXFLAGS += -I$(TFG_OPENLB_DIR)/include

# --- 3. Libreria "core" de OpenLB compilada con NUESTRA configuracion ---------
# OpenLB precompila 6 ficheros .cpp en libolbcore.a. Su Makefile la genera en
# $(OLB_ROOT)/build/lib con SU config.mk. Si nosotros compilamos con otra
# configuracion (por ejemplo con OpenMP o con GPU) esa libreria no encajaria.
# Por eso la compilamos aqui, en openlb/build/$(CONFIG)/, con nuestras flags.
# La lista de ficheros es la de la seccion "Core library" de $(OLB_ROOT)/Makefile.
TFG_BUILD_DIR := $(TFG_OPENLB_DIR)/build/$(CONFIG)
TFG_CORE_LIB  := $(TFG_BUILD_DIR)/libolbcore.a
TFG_CORE_SRC  := \
	communication/mpiManager.cpp \
	communication/ompManager.cpp \
	core/olbInit.cpp \
	core/expr.cpp \
	io/ostreamManager.cpp \
	utilities/log/log.cpp
TFG_CORE_OBJ  := $(addprefix $(TFG_BUILD_DIR)/core/,$(TFG_CORE_SRC:.cpp=.o))

# Nuestra carpeta de librerias va delante de las de OpenLB: el enlazador busca
# en los -L en orden, asi que encuentra NUESTRA libolbcore.a antes que la suya.
LDFLAGS := -L$(TFG_BUILD_DIR) $(LDFLAGS)

# --- 4. Objetivo por defecto ----------------------------------------------------
# Tiene que ser la PRIMERA regla que vea make, por eso va antes de incluir los
# ficheros de OpenLB (que definen su propio 'all').
.PHONY: tfg-all
tfg-all: dependencies $(TFG_CORE_LIB) $(EXAMPLE)

# --- 5. Reglas de compilacion de OpenLB ----------------------------------------
# Esto es lo mismo que hace $(OLB_ROOT)/default.mk, pero sin leer su config.mk:
# si la configuracion define un compilador CUDA aparte (CUDA_CXX) se usa el modo
# "mixed" (g++ para la parte de CPU y nvcc para la de GPU); si no, el "single".
ifdef CUDA_CXX
include $(OLB_ROOT)/default.mixed.mk
else
include $(OLB_ROOT)/default.single.mk
endif

# rules.mk de OpenLB define OLB_VERSION con 'git describe' de la carpeta ACTUAL,
# que aqui seria nuestro repo y no OpenLB. Lo sustituimos por la version real
# de OpenLB (fichero VERSION) para que el mensaje "[initialize] Version" no engane.
CXXFLAGS      += -UOLB_VERSION -DOLB_VERSION=\"$(OLB_RELEASE)\"
CUDA_CXXFLAGS += -UOLB_VERSION -DOLB_VERSION=\"$(OLB_RELEASE)\"

# Compilacion de nuestra libolbcore.a (mismas ordenes que el Makefile de OpenLB)
$(TFG_BUILD_DIR)/core/%.o: $(OLB_ROOT)/src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -fPIC -I$(OLB_ROOT)/src -c $< -o $@

$(TFG_CORE_LIB): $(TFG_CORE_OBJ)
	$(AR) rc $@ $^

# El ejecutable (y en modo mixed, el paso que busca simbolos que faltan)
# necesitan que nuestra libolbcore.a exista antes de enlazar.
$(EXAMPLE): | $(TFG_CORE_LIB)
build/missing.txt: | $(TFG_CORE_LIB)

.PHONY: clean-tfg-core
clean-tfg-core:
	rm -rf $(TFG_BUILD_DIR)

.PHONY: info
info:
	@echo "OLB_ROOT      = $(OLB_ROOT) (OpenLB $(OLB_RELEASE))"
	@echo "CONFIG        = $(CONFIG)"
	@echo "CXX           = $(CXX)"
	@echo "PLATFORMS     = $(PLATFORMS)"
	@echo "PARALLEL_MODE = $(PARALLEL_MODE)"
	@echo "CUDA_CXX      = $(CUDA_CXX)"
	@echo "CUDA_ARCH     = $(CUDA_ARCH)"
	@echo "core propio   = $(TFG_CORE_LIB)"
