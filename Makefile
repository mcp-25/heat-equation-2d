.DEFAULT_GOAL := all

EXEC = heat_cuda.out
NVCC = nvcc
CPPFLAGS =
NVCCFLAGS = -O2
LDFLAGS =
LDLIBS = -lm
OBJ_DIR = obj
NSYS_FLAGS = --trace=cuda,nvtx,osrt --stats=true --force-overwrite=true
PROFILE_SCENARIO = scenarios/0/input/field.bin

include student.mk

override PROFILE_DIR := artifacts
override PROFILE_OUT := $(PROFILE_DIR)/profile_report
NSYS := nsys

OBJS = $(OBJ_DIR)/main.o $(OBJ_DIR)/student.o

all: $(EXEC)

$(EXEC): $(OBJS) Makefile student.mk
	$(NVCC) $(NVCCFLAGS) $(LDFLAGS) -o $@ $(OBJS) $(LDLIBS)

$(OBJ_DIR)/main.o: src/main.cu src/heat.h Makefile student.mk
	@mkdir -p $(OBJ_DIR)
	$(NVCC) $(CPPFLAGS) -Isrc $(NVCCFLAGS) -c $< -o $@

$(OBJ_DIR)/student.o: student.cu src/heat.h Makefile student.mk
	@mkdir -p $(OBJ_DIR)
	$(NVCC) $(CPPFLAGS) -Isrc $(NVCCFLAGS) -c $< -o $@

debug: NVCCFLAGS = -g -G -O0
debug: clean all

# FULL=1 enables all bundled scenarios (0-5).
test: $(EXEC)
	FULL="$(FULL)" BINARY="$(EXEC)" python3 test_smoke.py

profile: $(EXEC)
	@mkdir -p $(PROFILE_DIR)
	$(NSYS) profile $(NSYS_FLAGS) -o $(PROFILE_OUT) ./$(EXEC) $(PROFILE_SCENARIO)

clean:
	rm -rf $(OBJ_DIR) $(PROFILE_DIR) $(EXEC)

.PHONY: all debug test profile clean
