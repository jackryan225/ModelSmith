XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib

MACOS_TARGET := -mmacosx-version-min=15.0
METAL4_TARGET := -mmacosx-version-min=26.4
COMMON_WARN := -Wall -Wextra -Werror
CXXFLAGS := -std=c++20 -O3 $(COMMON_WARN) $(MACOS_TARGET) -Iinclude -Isrc
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
METALFLAGS := -std=metal4.0 -O3 $(COMMON_WARN) $(METAL4_TARGET) -Isrc
LDFLAGS := -framework Foundation -framework Metal -framework IOKit

BUILD := build
METAL_BUILD := $(BUILD)/metal
OBJ_BUILD := $(BUILD)/obj

METAL_SOURCES := $(sort $(wildcard src/metal/*.metal))
METAL_HEADERS := $(sort $(wildcard src/abi/*.h src/metal/*.h))
METAL_AIRS := $(patsubst src/metal/%.metal,$(METAL_BUILD)/%.air,$(METAL_SOURCES))
METALLIB_OUT := $(BUILD)/inkling2.metallib

LIB_CXX_SOURCES := src/safetensors.cpp src/tokenizer.cpp
LIB_OBJCXX_SOURCES := src/metal_runtime.mm src/engine.mm
LIB_OBJS := \
	$(patsubst src/%.cpp,$(OBJ_BUILD)/%.o,$(LIB_CXX_SOURCES)) \
	$(patsubst src/%.mm,$(OBJ_BUILD)/%.o,$(LIB_OBJCXX_SOURCES))

MAIN_OBJ := $(OBJ_BUILD)/main.o
TEST_OBJ := $(OBJ_BUILD)/test_kernels.o

TARGET := $(BUILD)/inkling2
TEST_BIN := $(BUILD)/test_kernels
STATIC_LIB := $(BUILD)/libinkling2_metal.a

# Optional external DSpark integration (OFF by default)
ENABLE_DSPARK ?= 0
DSPARK_DIR ?= ../inkling2-dspark

ifeq ($(ENABLE_DSPARK),1)
DSPARK_INC := $(DSPARK_DIR)/include
DSPARK_LIB := $(DSPARK_DIR)/build/libinkling2_dspark.a
TURBO_OBJ := $(OBJ_BUILD)/turbo_main.o
TURBO_TARGET := $(BUILD)/inkling2-turbo
ALL_TARGETS := $(TARGET) $(TURBO_TARGET) $(STATIC_LIB) $(METALLIB_OUT)
else
ALL_TARGETS := $(TARGET) $(STATIC_LIB) $(METALLIB_OUT)
endif

.PHONY: all lib test clean

all: $(ALL_TARGETS)

lib: $(STATIC_LIB) $(METALLIB_OUT)

test: $(TEST_BIN) $(METALLIB_OUT)

$(BUILD) $(METAL_BUILD) $(OBJ_BUILD):
	@mkdir -p $@

$(METAL_BUILD)/%.air: src/metal/%.metal $(METAL_HEADERS) | $(METAL_BUILD)
	$(METAL) $(METALFLAGS) -c $< -o $@

$(METALLIB_OUT): $(METAL_AIRS) | $(BUILD)
	$(METALLIB) $(METAL_AIRS) -o $@

$(OBJ_BUILD)/%.o: src/%.cpp include/inkling2/*.hpp src/abi/kernel_abi.h | $(OBJ_BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_BUILD)/%.o: src/%.mm include/inkling2/*.hpp src/abi/kernel_abi.h src/metal_runtime.hpp | $(OBJ_BUILD)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(OBJ_BUILD)/test_kernels.o: tests/test_kernels.mm include/inkling2/*.hpp src/abi/kernel_abi.h src/metal_runtime.hpp | $(OBJ_BUILD)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(STATIC_LIB): $(LIB_OBJS) | $(BUILD)
	ar rcs $@ $(LIB_OBJS)

$(TARGET): $(LIB_OBJS) $(MAIN_OBJ) $(METALLIB_OUT)
	$(CXX) $(OBJCXXFLAGS) $(LIB_OBJS) $(MAIN_OBJ) $(LDFLAGS) -o $@

ifeq ($(ENABLE_DSPARK),1)
$(OBJ_BUILD)/turbo_main.o: src/turbo_main.cpp include/inkling2/*.hpp $(DSPARK_INC)/*.hpp | $(OBJ_BUILD)
	$(CXX) $(CXXFLAGS) -I$(DSPARK_INC) -c $< -o $@

$(TURBO_TARGET): $(STATIC_LIB) $(TURBO_OBJ) $(DSPARK_LIB) $(METALLIB_OUT)
	$(CXX) $(OBJCXXFLAGS) $(TURBO_OBJ) $(STATIC_LIB) $(DSPARK_LIB) $(LDFLAGS) -o $@
endif

$(TEST_BIN): $(LIB_OBJS) $(TEST_OBJ) $(METALLIB_OUT)
	$(CXX) $(OBJCXXFLAGS) $(LIB_OBJS) $(TEST_OBJ) $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD)
