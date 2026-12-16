CC      ?= gcc
MCPU    ?= gfx1151
OPENMP  ?= -fopenmp
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Wshadow -Isrc $(OPENMP) $(EXTRA_CFLAGS)
LDFLAGS := -lm -lpthread -lpcre2-8

# Intel E810 RoCEv2 via libibverbs when the headers are installed.
HAVE_IBVERBS := $(shell test -f /usr/include/infiniband/verbs.h && echo 1 || echo 0)
ifeq ($(HAVE_IBVERBS),1)
  CFLAGS  += -DGORGONZOLA_HAVE_IBVERBS
  LDFLAGS += -libverbs
endif

CORE := src/kfd.c src/hsaco.c src/rdma.c src/gguf.c src/quant.c src/ds41_model.c src/ds41_cpu.c src/ds41.c
SRCS := $(CORE) src/server.c

.PHONY: all kernels test clean FORCE

all: build/gorgonzola

build:
	@mkdir -p build

HDRS := $(wildcard src/*.h) src/abi_hash.h kernels/ds41_quant.h kernels/ds41_math.h kernels/ds41_abi.h

# Recompute even if a checkout removed a kernel or preserved timestamps.
src/abi_hash.h: FORCE
	@bash kernels/build_kernels.sh --header $@

build/gorgonzola: build $(SRCS) $(HDRS) src/main.c
	$(CC) $(CFLAGS) $(SRCS) src/main.c -o $@ $(LDFLAGS)

UNIT_SRCS := $(SRCS) tests/test_unit.c tests/ds41_fixture.c
build/test_unit: build $(UNIT_SRCS) $(HDRS) tests/ds41_fixture.h kernels/entry.h
	$(CC) $(CFLAGS) -Itests $(UNIT_SRCS) -o $@ -Wl,--wrap=ioctl $(LDFLAGS)

build/check_hsaco: build src/kfd.c src/hsaco.c $(HDRS) tools/check_hsaco.c
	$(CC) $(CFLAGS) src/kfd.c src/hsaco.c tools/check_hsaco.c -o $@ $(LDFLAGS)

kernels: build src/abi_hash.h
	GORGONZOLA_MCPU=$(MCPU) bash kernels/build_kernels.sh build/kernels
	$(MAKE) build/check_hsaco
	./build/check_hsaco build/kernels/*.hsaco

test: build/test_unit
	./build/test_unit

clean:
	rm -rf build src/abi_hash.h
