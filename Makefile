# Build with:  mingw32-make        (MSYS2 / MinGW on Windows)
#        or:  make                (Linux / macOS with g++ or clang++)
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -Wall -Wextra -flto
LDFLAGS  ?= -flto -static

ifeq ($(OS),Windows_NT)
  EXE := .exe
endif

SRC := src/board.cpp src/eval.cpp src/search.cpp src/main.cpp
BIN := build/abalone$(EXE)

all: $(BIN)

$(BIN): $(SRC) src/board.h src/eval.h src/search.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ $(LDFLAGS)

clean:
	rm -rf build

.PHONY: all clean
