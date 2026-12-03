# Build with:  mingw32-make        (MSYS2 / MinGW on Windows)
#        or:  make                (Linux / macOS with g++ or clang++)
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -Wall -Wextra -flto
LDFLAGS  ?= -flto -static -pthread

ifeq ($(OS),Windows_NT)
  EXE := .exe
endif

SRC := src/board.cpp src/eval.cpp src/gus.cpp src/nnue.cpp src/search.cpp src/main.cpp
BIN := build/abalone$(EXE)

all: $(BIN)

$(BIN): $(SRC) src/board.h src/eval.h src/gus.h src/nnue.h src/search.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ $(LDFLAGS)

# Browser build: compiles the engine to WebAssembly for the game in docs/.
# Needs Emscripten (em++ on PATH, e.g. after running emsdk_env).
EMCC     ?= em++
WEB_SRC  := src/board.cpp src/eval.cpp src/gus.cpp src/nnue.cpp src/search.cpp src/wasm.cpp
WEB_OUT  := docs/engine.js

web: $(WEB_OUT)

$(WEB_OUT): $(WEB_SRC) src/board.h src/eval.h src/nnue.h src/search.h
	$(EMCC) -O3 -std=c++20 $(WEB_SRC) -o $@ \
	  -sMODULARIZE=1 -sEXPORT_NAME=createEngine -sENVIRONMENT=worker \
	  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=67108864 -sSTACK_SIZE=8388608 \
	  -sEXPORTED_FUNCTIONS=_ab_new_game,_ab_state,_ab_play,_ab_ai_move,_ab_undo,_ab_load_net,_ab_analyse \
	  -sEXPORTED_RUNTIME_METHODS=cwrap
# docs/weights/ holds copies of weights/*.json for the site; copy them again if the weights change.

clean:
	rm -rf build

.PHONY: all clean web
