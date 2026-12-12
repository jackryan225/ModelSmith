XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib

V2_SRC := ../inkling2-metal-opt-v2/src
DF2_DIR := ../dflash2_inkling2_v2

COMMON_WARN := -Wall -Wextra -Werror
METAL3_TARGET := -mmacosx-version-min=15.0
METAL4_TARGET := -mmacosx-version-min=26.4

METAL3_INK_FLAGS := -std=metal3.2 -O3 $(COMMON_WARN) $(METAL3_TARGET) -Isrc/metal -I$(V2_SRC)
METAL3_DF2_FLAGS := -std=metal3.2 -O3 $(COMMON_WARN) $(METAL3_TARGET) -I$(DF2_DIR)

METAL4_INK_FLAGS := -std=metal4.0 -O3 $(COMMON_WARN) $(METAL4_TARGET) -I$(V2_SRC)
METAL4_DF2_FLAGS := -std=metal4.0 -O3 $(COMMON_WARN) $(METAL4_TARGET) -I$(DF2_DIR)

OBJCXXFLAGS := -std=c++20 -O3 $(COMMON_WARN) $(METAL4_TARGET) -fobjc-arc -I$(V2_SRC) -I$(DF2_DIR)
LDFLAGS := -framework Foundation -framework Metal

BUILD := build
M3_METAL_BUILD := $(BUILD)/metal3
M3_DF2_BUILD := $(BUILD)/dflash2_m3
M4_METAL_BUILD := $(BUILD)/metal4_ref
M4_DF2_BUILD := $(BUILD)/dflash2_m4_ref

INK_M3_SOURCES := $(sort $(wildcard src/metal/*_m3.metal))
INK_M3_AIRS := $(patsubst src/metal/%.metal,$(M3_METAL_BUILD)/%.air,$(INK_M3_SOURCES))
INK_M3_METALLIB := $(BUILD)/inkling2_m3.metallib
DF2_M3_METALLIB := $(BUILD)/dflash2_kernels_m3.metallib

INK_M4_SOURCES := $(sort $(wildcard $(V2_SRC)/metal/*.metal))
INK_M4_AIRS := $(patsubst $(V2_SRC)/metal/%.metal,$(M4_METAL_BUILD)/%.air,$(INK_M4_SOURCES))
INK_M4_REF := $(BUILD)/ref_inkling2_m4.metallib
DF2_M4_REF := $(BUILD)/ref_dflash2_m4.metallib

TEST_BIN := $(BUILD)/test_m3_parity

.PHONY: all m3 metallibs ref test clean

all: m3 $(TEST_BIN)

m3: $(INK_M3_METALLIB) $(DF2_M3_METALLIB)

metallibs: m3

ref: $(INK_M4_REF) $(DF2_M4_REF)

$(BUILD) $(M3_METAL_BUILD) $(M3_DF2_BUILD) $(M4_METAL_BUILD) $(M4_DF2_BUILD):
	@mkdir -p $@

# Metal 3.2 inkling2_m3.metallib
$(M3_METAL_BUILD)/%.air: src/metal/%.metal src/metal/m3_sg_helpers.h $(V2_SRC)/metal/common.h $(V2_SRC)/abi/kernel_abi.h | $(M3_METAL_BUILD)
	$(METAL) $(METAL3_INK_FLAGS) -c $< -o $@

$(INK_M3_METALLIB): $(INK_M3_AIRS) | $(BUILD)
	$(METALLIB) $(INK_M3_AIRS) -o $@

# Metal 3.2 dflash2_kernels_m3.metallib
$(M3_DF2_BUILD)/dflash2_kernels_m3.air: src/dflash2/dflash2_kernels_m3.metal $(DF2_DIR)/dflash2_abi.h | $(M3_DF2_BUILD)
	$(METAL) $(METAL3_DF2_FLAGS) -c $< -o $@

$(DF2_M3_METALLIB): $(M3_DF2_BUILD)/dflash2_kernels_m3.air | $(BUILD)
	$(METALLIB) $< -o $@

# Metal 4.0 reference metallibs (built locally into metal3_port/build for parity comparison)
$(M4_METAL_BUILD)/%.air: $(V2_SRC)/metal/%.metal $(V2_SRC)/metal/common.h $(V2_SRC)/abi/kernel_abi.h | $(M4_METAL_BUILD)
	$(METAL) $(METAL4_INK_FLAGS) -c $< -o $@

$(INK_M4_REF): $(INK_M4_AIRS) | $(BUILD)
	$(METALLIB) $(INK_M4_AIRS) -o $@

$(M4_DF2_BUILD)/dflash2_kernels.air: $(DF2_DIR)/dflash2_kernels.metal $(DF2_DIR)/dflash2_abi.h | $(M4_DF2_BUILD)
	$(METAL) $(METAL4_DF2_FLAGS) -c $< -o $@

$(DF2_M4_REF): $(M4_DF2_BUILD)/dflash2_kernels.air | $(BUILD)
	$(METALLIB) $< -o $@

# Parity & efficiency ratio test binary
$(TEST_BIN): tests/test_m3_parity.mm $(V2_SRC)/abi/kernel_abi.h $(DF2_DIR)/dflash2_abi.h | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< $(LDFLAGS) -o $@

test: m3 ref $(TEST_BIN)
	./$(TEST_BIN) $(INK_M4_REF) $(INK_M3_METALLIB) $(DF2_M4_REF) $(DF2_M3_METALLIB)

clean:
	rm -rf $(BUILD)
