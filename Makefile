# Helpers around Meson. Build directories live under build/.
#   make            debug build (sanitizers, strict warnings)  -> ./bench-debug
#   make release    optimized build used for all reported numbers -> ./bench
#   make install    release build installed as sysbench (~/.local/bin by default)
#   make test       fast tests on the debug build; make test-release for the release build
#   make limits     run the full suite and save it to $(LIMITS)
#   make smoke      x86-64 Linux build + run in Docker (AVX2, SSE2, AVX-512 compile)
#   make clean      remove compiled files, keep the configured build directories
#   make nuke       remove build/ and the binary links (next build configures afresh)

MESON    ?= meson
DOCKER   ?= docker
SMOKE_IMG = sysbench-smoke
LIMITS   ?= $(HOME)/.agents/machine_limits.txt

# Replace make's built-in CC=cc, but keep environment/command-line overrides.
ifeq ($(origin CC), default)
CC = clang
endif
export CC

.PHONY: all debug release install test test-release limits smoke clean nuke help

all: debug

build/debug/build.ninja:
	$(MESON) setup build/debug -Ddebug=true -Doptimization=g -Db_sanitize=address,undefined -Db_lundef=false

build/release/build.ninja:
	$(MESON) setup build/release --buildtype=release -Db_lto=true -Db_pie=true

debug: build/debug/build.ninja
	$(MESON) compile -C build/debug
	ln -sf build/debug/sysbench bench-debug

release: build/release/build.ninja
	$(MESON) compile -C build/release
	ln -sf build/release/sysbench bench

install: release
	$(MESON) install -C build/release

test: debug
	$(MESON) test -C build/debug --suite fast

test-release: release
	$(MESON) test -C build/release --suite fast

# The old file is replaced only when every result succeeded, and kept in build/.
limits: release
	@echo "Full suite, ~2 min; leave the machine idle. Follow: tail -f build/limits.txt"
	@{ echo "# $$(./bench --version), run $$(date '+%Y-%m-%d %H:%M')"; echo; ./bench; } > build/limits.txt || \
	  { grep -E ' error |failed:' build/limits.txt; echo "Errors above; $(LIMITS) not changed"; exit 1; }
	@mkdir -p "$$(dirname "$(LIMITS)")"
	@if [ -f "$(LIMITS)" ]; then cp "$(LIMITS)" build/limits.old.txt; fi
	@cp build/limits.txt "$(LIMITS)"
	@echo "Updated $(LIMITS) (previous one, if any: build/limits.old.txt)"
	@if grep NOISY build/limits.txt; then echo "Rerun on a quieter machine for better numbers"; fi

smoke:
	$(DOCKER) build --platform linux/amd64 -f docker/Dockerfile -t $(SMOKE_IMG) .
	$(DOCKER) run --rm --platform linux/amd64 $(SMOKE_IMG)

clean:
	@for d in build/debug build/release; do [ ! -d $$d ] || $(MESON) compile --clean -C $$d || exit 1; done

nuke:
	rm -rf build bench bench-debug

help:
	@sed -n '2,10p' Makefile
