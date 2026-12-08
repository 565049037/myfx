# SPDX-FileCopyrightText: 2026 HUANG Qiu-yu
# SPDX-License-Identifier: GPL-3.0-or-later

NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17
VDIFIO_CPPFLAGS ?=
VDIFIO_LDLIBS ?= -lvdifio

.PHONY: all clean

all: build/myfx_gpu

build/myfx_gpu: src/myfx.cu src/input_config.cpp src/input_config.hpp
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -Xcompiler=-pthread $(VDIFIO_CPPFLAGS) src/myfx.cu src/input_config.cpp -o $@ $(VDIFIO_LDLIBS) -lcufft

clean:
	$(RM) build/myfx_gpu
