# FlintLM — Pure C++20 / Native CUDA C++ Build System
# Supports multi-architecture NVIDIA GPUs: sm_80 (Ampere), sm_86, sm_89 (Ada),
# sm_90 (Hopper), sm_120 / sm_120a (Blackwell), with auto-detection and ARCH= override.

BUILD_DIR  ?= build
CUDA_HOME  ?= /usr/local/cuda
CXX        ?= g++
NVCC       ?= $(CUDA_HOME)/bin/nvcc
UNAME_S    := $(shell uname -s)

# Detect CUDA availability unless CPU_ONLY=1 is set explicitly
ifneq ($(CPU_ONLY),1)
  HAS_NVCC := $(shell test -x "$(NVCC)" && echo 1 || echo 0)
else
  HAS_NVCC := 0
endif

# Auto-detect GPU SM architecture via nvidia-smi when ARCH is not overridden
ifeq ($(HAS_NVCC),1)
  ifndef ARCH
    DETECTED_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .\r\n')
    ifneq ($(DETECTED_CC),)
      ARCH := sm_$(DETECTED_CC)
    else
      ARCH := sm_80
    endif
  endif

  # Support ARCH_ALL=1 for multi-architecture fatbin release builds
  ifeq ($(ARCH_ALL),1)
    NVCC_GENCODE := \
      -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 \
      -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_90,code=sm_90 \
      -gencode arch=compute_120,code=sm_120 \
      -gencode arch=compute_120,code=compute_120
    ARCH_LABEL := multi-sm_80-86-89-90-120
  else
    COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(ARCH))
    NVCC_GENCODE := -gencode arch=$(COMPUTE_ARCH),code=$(ARCH)
    ARCH_LABEL   := $(ARCH)
  endif
else
  ARCH       := cpu-only
  ARCH_LABEL := cpu-only
endif

FLINT_VERSION := 0.1.0-m0

# Compiler flags (strict warnings, zero Python/PyTorch dependencies)
COMMON_DEFS := -DFLINT_VERSION_STR=\"$(FLINT_VERSION)\" -DFLINT_CUDA_ARCH_STR=\"$(ARCH_LABEL)\"
CXXFLAGS    := -std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread -MMD -MP -Iinclude $(COMMON_DEFS)
LDFLAGS     := -pthread
NVCC_LDFLAGS := -Xcompiler -pthread

ifeq ($(UNAME_S),Linux)
  LDFLAGS      += -ldl
  NVCC_LDFLAGS += -ldl
endif

ifeq ($(DEBUG),1)
  CXXFLAGS := $(filter-out -O3,$(CXXFLAGS)) -O0 -g
endif

ifeq ($(HAS_NVCC),1)
  CXXFLAGS  += -DFLINT_HAS_CUDA=1 -isystem $(CUDA_HOME)/include
  NVCCFLAGS := -std=c++20 -O3 -lineinfo --expt-relaxed-constexpr \
               $(NVCC_GENCODE) -Iinclude -isystem $(CUDA_HOME)/include \
               -DFLINT_HAS_CUDA=1 $(COMMON_DEFS) \
               -Xcompiler "-Wall -Wextra -pthread"
  ifeq ($(DEBUG),1)
    NVCCFLAGS := $(filter-out -O3,$(NVCCFLAGS)) -G -g
  endif
  CUDA_LIBS    := -L$(CUDA_HOME)/lib64 -lcudart -lcublasLt -lcublas
  LDFLAGS      += $(CUDA_LIBS) -Wl,-rpath,$(CUDA_HOME)/lib64
  NVCC_LDFLAGS += $(CUDA_LIBS) -Xlinker -rpath,$(CUDA_HOME)/lib64
endif

PUBLIC_HEADERS := $(wildcard include/flint/*.hpp)
CUDA_HEADERS   := $(PUBLIC_HEADERS) $(wildcard src/*/*.hpp src/*/*.cuh)

# Source discovery (automatically picks up module implementations while excluding standalone *_main files)
ALL_CPP_SRCS := $(wildcard src/common/*.cpp src/data/*.cpp src/tokenizer/*.cpp \
                           src/model/*.cpp src/train/*.cpp src/align/*.cpp \
                           src/infer/*.cpp src/eval/*.cpp)
LIB_CPP_SRCS := $(filter-out %_main.cpp,$(ALL_CPP_SRCS))

ifeq ($(HAS_NVCC),1)
  ALL_CU_SRCS := $(wildcard src/common/*.cu src/kernels/*.cu src/model/*.cu \
                            src/train/*.cu src/align/*.cu src/infer/*.cu src/eval/*.cu)
  LIB_CU_SRCS := $(filter-out %_main.cu,$(ALL_CU_SRCS))
else
  LIB_CU_SRCS :=
endif

LIB_CPP_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(LIB_CPP_SRCS))
LIB_CU_OBJS  := $(patsubst src/%.cu,$(BUILD_DIR)/obj/%.cu.o,$(LIB_CU_SRCS))
MAIN_OBJ     := $(BUILD_DIR)/obj/main.o
CPP_DEPS     := $(LIB_CPP_OBJS:.o=.d) $(MAIN_OBJ:.o=.d)

FLINT_BIN    := $(BUILD_DIR)/flint
FLINT_LIB    := $(BUILD_DIR)/libflint.a

# Test & benchmark auto-discovery
TEST_CPP_SRCS  := $(wildcard tests/test_*.cpp)
TEST_CPP_BINS  := $(patsubst tests/%.cpp,$(BUILD_DIR)/%,$(TEST_CPP_SRCS))
ifeq ($(HAS_NVCC),1)
  TEST_CU_SRCS  := $(wildcard tests/test_*.cu)
  BENCH_CU_SRCS := $(wildcard tests/bench_*.cu)
  TEST_CU_BINS  := $(patsubst tests/%.cu,$(BUILD_DIR)/%,$(TEST_CU_SRCS))
  BENCH_CU_BINS := $(patsubst tests/%.cu,$(BUILD_DIR)/%,$(BENCH_CU_SRCS))
else
  TEST_CU_BINS  :=
  BENCH_CU_BINS :=
endif

.PHONY: all info flint tests benchmarks test-m0 clean

all: $(FLINT_BIN)

flint: $(FLINT_BIN)

info:
	@echo "FlintLM Build Configuration:"
	@echo "  OS        : $(UNAME_S)"
	@echo "  CXX       : $(CXX)"
	@echo "  HAS_NVCC  : $(HAS_NVCC)"
	@echo "  NVCC      : $(NVCC)"
	@echo "  ARCH      : $(ARCH) -> $(ARCH_LABEL)"
	@echo "  GENCODE   : $(NVCC_GENCODE)"
	@echo "  CPP_SRCS  : $(words $(LIB_CPP_SRCS)) files"
	@echo "  CU_SRCS   : $(words $(LIB_CU_SRCS)) files"

$(BUILD_DIR)/obj/%.o: src/%.cpp $(PUBLIC_HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/obj/%.cu.o: src/%.cu $(CUDA_HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(FLINT_LIB): $(LIB_CPP_OBJS) $(LIB_CU_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

# Direct-link object files into flint so strong cmd_* symbols always override weak stubs in main.o
$(FLINT_BIN): $(MAIN_OBJ) $(LIB_CPP_OBJS) $(LIB_CU_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(MAIN_OBJ) $(LIB_CPP_OBJS) $(LIB_CU_OBJS) -o $@ $(LDFLAGS)

# Generic rules for C++20 and CUDA tests / benchmarks
$(BUILD_DIR)/test_%: tests/test_%.cpp $(FLINT_LIB) $(PUBLIC_HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(FLINT_LIB) -o $@ $(LDFLAGS)

ifeq ($(HAS_NVCC),1)
$(BUILD_DIR)/test_%: tests/test_%.cu $(FLINT_LIB) $(CUDA_HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $< $(FLINT_LIB) -o $@ $(NVCC_LDFLAGS)

$(BUILD_DIR)/bench_%: tests/bench_%.cu $(FLINT_LIB) $(CUDA_HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $< $(FLINT_LIB) -o $@ $(NVCC_LDFLAGS)
endif

tests: $(TEST_CPP_BINS) $(TEST_CU_BINS)

benchmarks: $(BENCH_CU_BINS)

test-m0: $(FLINT_BIN)
	./$(FLINT_BIN) version
	./$(FLINT_BIN) check-config configs/flint_125m.conf configs/vram_16g.conf
	./$(FLINT_BIN) check-config configs/flint_320m.conf configs/vram_16g.conf
	./$(FLINT_BIN) check-config configs/flint_125m.conf configs/vram_8g.conf
	./$(FLINT_BIN) check-config configs/flint_320m.conf configs/vram_24g.conf
	./$(FLINT_BIN) check-gpu --config configs/vram_16g.conf --simulate-alloc-mb 12288

clean:
	rm -rf $(BUILD_DIR)

-include $(CPP_DEPS)
