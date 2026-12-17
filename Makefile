.DEFAULT_GOAL := all

CMAKE ?= cmake
BUILD_TYPE ?= Release
BUILD_JOBS ?=
FAISS_CMAKE_ARGS ?=
DISKANN_CMAKE_ARGS ?=

FAISS_SOURCE := algorithms/faiss-garena
FAISS_BUILD := $(FAISS_SOURCE)/build
FIG13_BUILD := $(FAISS_SOURCE)/build-fig13
DISKANN_SOURCE := algorithms/diskann-garena
DISKANN_BUILD := $(DISKANN_SOURCE)/build
FAISS_TARGETS := garena_serial_hnsw garena_parallel_hnsw \
	garena_serial_nsg garena_parallel_nsg
DISKANN_TARGETS := garena_serial_vamana garena_parallel_vamana

PARALLEL_ARGS := --parallel $(BUILD_JOBS)

.PHONY: all ae-build ae-fig13 faiss diskann help

all: faiss diskann

ae-build: FAISS_TARGETS := garena_serial_hnsw garena_parallel_hnsw garena_parallel_nsg
ae-build: faiss ae-fig13

# Both passes use this optimized, assertion-enabled HNSW binary.
ae-fig13:
	$(CMAKE) -S $(FAISS_SOURCE) -B $(FIG13_BUILD) \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE=-O3 \
		-DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DFAISS_OPT_LEVEL=OFF
	$(CMAKE) --build $(FIG13_BUILD) $(PARALLEL_ARGS) --target garena_parallel_hnsw

faiss:
	$(CMAKE) -S $(FAISS_SOURCE) -B $(FAISS_BUILD) \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DFAISS_ENABLE_GPU=OFF \
		-DFAISS_ENABLE_PYTHON=OFF \
		$(FAISS_CMAKE_ARGS)
	$(CMAKE) --build $(FAISS_BUILD) $(PARALLEL_ARGS) --target $(FAISS_TARGETS)

diskann:
	$(CMAKE) -S $(DISKANN_SOURCE) -B $(DISKANN_BUILD) \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DDISKANN_RELEASE_UNUSED_TCMALLOC_MEMORY_AT_CHECKPOINTS=OFF \
		-DPORTABLE=ON \
		$(DISKANN_CMAKE_ARGS)
	$(CMAKE) --build $(DISKANN_BUILD) $(PARALLEL_ARGS) --target $(DISKANN_TARGETS)

help:
	@printf '%s\n' \
		'GArena build targets:' \
		'  make -j             Configure and build Faiss and DiskANN backends' \
		'  make ae-build       Precompile every AE backend entry point' \
		'  make ae-fig13       Precompile the Figure 13 HNSW variant' \
		'  make -j faiss       Configure and build HNSW/NSG backends only' \
		'  make -j diskann     Configure and build the Vamana backend only' \
		'  make help           Show this help' \
		'' \
		'Variables:' \
		'  BUILD_TYPE=Release  CMake build type (default: Release)' \
		'  BUILD_JOBS=N        Limit each CMake build to N parallel jobs' \
		'  CMAKE=cmake         CMake executable (default: cmake)' \
		'  FAISS_CMAKE_ARGS=...    Extra Faiss configure arguments' \
		'  DISKANN_CMAKE_ARGS=...  Extra DiskANN configure arguments'
