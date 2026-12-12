XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
MACOS_FLAG := -mmacosx-version-min=15.0

METAL_V2 := inkling2-metal-opt-v2
DF2_V2 := dflash2_inkling2_v2
METAL3_PORT := metal3_port
BUILD := build
OUT_BIN := $(BUILD)/inkling2-metal-turbo

# Optional external DSpark integration (OFF by default; zero external paths required)
ENABLE_DSPARK ?= 0
DSPARK_DIR ?= ../inkling2-dspark

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror $(MACOS_FLAG) \
	-Isrc -I$(METAL_V2)/include -I$(DF2_V2)
LDFLAGS := -framework Foundation -framework Metal -framework IOKit
EXTRA_LIBS :=

ifeq ($(ENABLE_DSPARK),1)
CXXFLAGS += -DENABLE_DSPARK -I$(DSPARK_DIR)/include
EXTRA_LIBS += $(DSPARK_DIR)/build/libinkling2_dspark.a
endif

.PHONY: all metal metal3 df2 bin self-test test clean

all: metal metal3 df2 bin

$(BUILD):
	@mkdir -p $(BUILD)

metal:
	$(MAKE) -C $(METAL_V2) ENABLE_DSPARK=$(ENABLE_DSPARK) DSPARK_DIR=$(DSPARK_DIR) lib

metal3:
	$(MAKE) -C $(METAL3_PORT) metallibs

df2: metal
	$(MAKE) -C $(DF2_V2) all

bin: metal metal3 df2 | $(BUILD)
	cp $(METAL_V2)/build/inkling2.metallib $(BUILD)/inkling2.metallib
	cp $(DF2_V2)/build/dflash2_kernels.metallib $(BUILD)/dflash2_kernels.metallib
	cp $(METAL3_PORT)/build/inkling2_m3.metallib $(BUILD)/inkling2_m3.metallib
	cp $(METAL3_PORT)/build/dflash2_kernels_m3.metallib $(BUILD)/dflash2_kernels_m3.metallib
	$(CXX) $(CXXFLAGS) src/cli_main.cpp \
		$(DF2_V2)/build/libdflash2_inkling2.a \
		$(METAL_V2)/build/libinkling2_metal.a \
		$(EXTRA_LIBS) \
		$(LDFLAGS) -o $(OUT_BIN)

self-test: bin
	./$(OUT_BIN) --self-test-leviathan

test:
	$(MAKE) -C $(METAL_V2) test
	./$(METAL_V2)/build/test_kernels $(METAL_V2)/build/inkling2.metallib

clean:
	$(MAKE) -C $(METAL_V2) clean
	$(MAKE) -C $(METAL3_PORT) clean
	$(MAKE) -C $(DF2_V2) clean
	rm -rf $(BUILD)
