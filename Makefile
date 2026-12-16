CC      ?= gcc
TARGET  ?= 395
MCPU    ?= gfx1151
CFLAGS  := -std=c11 -O3 -Wall -Wextra -DGORGONZOLA_TARGET=$(TARGET) -Isrc $(EXTRA_CFLAGS)
LDFLAGS := -lm -lpthread

# Auto-detect libibverbs for Intel E810 SFP28 RoCEv2 RDMA
HAVE_IBVERBS := $(shell test -f /usr/include/infiniband/verbs.h && echo 1 || echo 0)
ifeq ($(HAVE_IBVERBS),1)
  CFLAGS  += -DGORGONZOLA_HAVE_IBVERBS
  LDFLAGS += -libverbs
endif

SRCS := src/arch.c src/gzla.c src/kfd.c src/hsaco.c src/rdma.c src/engine.c src/gguf.c src/qwen4.c src/server.c

.PHONY: all kernels test test-kernels clean FORCE

all: build/gorgonzola

build:
	@mkdir -p build

HDRS := $(wildcard src/*.h) src/abi_hash.h

# Recompute even if a checkout removed a kernel or preserved timestamps.
src/abi_hash.h: FORCE
	@bash kernels/build_kernels.sh --header $@

build/gorgonzola: build $(SRCS) $(HDRS) src/main.c
	$(CC) $(CFLAGS) $(SRCS) src/main.c -o $@ $(LDFLAGS)

UNIT_SRCS := $(filter-out src/engine.c,$(SRCS)) tests/test_unit.c tests/test_selection.c
build/test_unit: build $(UNIT_SRCS) $(HDRS) kernels/entry.h kernels/selection.h kernels/attention.h kernels/tp_moe.h
	$(CC) $(CFLAGS) $(UNIT_SRCS) -o $@ -Wl,--wrap=ioctl $(LDFLAGS)

build/check_hsaco: build src/arch.c src/kfd.c src/hsaco.c $(HDRS) tools/check_hsaco.c
	$(CC) $(CFLAGS) src/arch.c src/kfd.c src/hsaco.c tools/check_hsaco.c -o $@ $(LDFLAGS)

kernels: build src/abi_hash.h
	GORGONZOLA_MCPU=$(MCPU) bash kernels/build_kernels.sh build/kernels
	$(MAKE) build/check_hsaco
	./build/check_hsaco build/kernels/*.hsaco

test: build/test_unit
	./build/test_unit
	python3 tests/test_pack.py

MOCK_KFD := open close alloc free destroy_queue dispatch_sync
build/mock_gorgonzola: build $(SRCS) $(HDRS) src/main.c tests/mock_kfd.c
	$(CC) $(CFLAGS) $(SRCS) src/main.c tests/mock_kfd.c -o $@ \
	    $(foreach name,$(MOCK_KFD),-Wl,--wrap=gzla_kfd_$(name)) $(LDFLAGS)

test-kernels: kernels
	$(MAKE) build/mock_gorgonzola
	python3 tests/test_models.py

clean:
	rm -rf build src/abi_hash.h
