XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib
AR := $(XCRUN) -sdk macosx ar

MACOS_FLAG := -mmacosx-version-min=15.0
METAL4_FLAG := -mmacosx-version-min=26.4
METAL_OPT_INC := ../inkling2-metal-opt-v2/include

METALFLAGS := -std=metal4.0 -O3 -Wall -Wextra -Werror $(METAL4_FLAG) -I.
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror $(MACOS_FLAG) -I. -I$(METAL_OPT_INC)
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LINKFLAGS := -framework Foundation -framework Metal -framework IOKit

BUILD := build
METALLIB_OUT := $(BUILD)/dflash2_kernels.metallib
STATIC_LIB := $(BUILD)/libdflash2_inkling2.a

.PHONY: all clean

all: $(METALLIB_OUT) $(STATIC_LIB)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/dflash2_kernels.air: dflash2_kernels.metal dflash2_abi.h | $(BUILD)
	$(METAL) $(METALFLAGS) -c $< -o $@

$(METALLIB_OUT): $(BUILD)/dflash2_kernels.air
	$(METALLIB) $< -o $@

$(BUILD)/dflash2_drafter.o: dflash2_drafter.mm dflash2_drafter.hpp dflash2_abi.h safetensors_mmap.hpp | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(STATIC_LIB): $(BUILD)/dflash2_drafter.o
	$(AR) rcs $@ $^

clean:
	rm -rf $(BUILD)
