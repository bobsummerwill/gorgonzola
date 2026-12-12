CC      ?= gcc
TARGET  ?= 395
MCPU    ?= gfx1151
CFLAGS  := -std=c11 -O3 -Wall -Wextra -DGORGONZOLA_TARGET=$(TARGET) -Isrc
LDFLAGS := -lm -lpthread

# Auto-detect libibverbs for Intel E810 SFP28 RoCEv2 RDMA
HAVE_IBVERBS := $(shell test -f /usr/include/infiniband/verbs.h && echo 1 || echo 0)
ifeq ($(HAVE_IBVERBS),1)
  CFLAGS  += -DGORGONZOLA_HAVE_IBVERBS
  LDFLAGS += -libverbs
endif

SRCS := src/arch.c src/gzla.c src/kfd.c src/hsaco.c src/rdma.c src/engine.c src/gguf.c src/qwen4.c src/server.c

.PHONY: all kernels test clean

all: build/gorgonzola

build:
	@mkdir -p build

HDRS := $(wildcard src/*.h)

build/gorgonzola: build $(SRCS) $(HDRS) src/main.c
	$(CC) $(CFLAGS) $(SRCS) src/main.c -o $@ $(LDFLAGS)

build/test_unit: build src/arch.c src/gzla.c src/hsaco.c src/kfd.c src/rdma.c src/gguf.c src/qwen4.c src/server.c $(HDRS) tests/test_unit.c
	$(CC) $(CFLAGS) src/arch.c src/gzla.c src/hsaco.c src/kfd.c src/rdma.c src/gguf.c src/qwen4.c src/server.c tests/test_unit.c -o $@ $(LDFLAGS)

kernels:
	GORGONZOLA_MCPU=$(MCPU) bash kernels/build_kernels.sh build/kernels

test: build/test_unit
	./build/test_unit
	python3 tests/test_pack.py

clean:
	rm -rf build
