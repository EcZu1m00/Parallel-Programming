CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pedantic -pthread

all: mandelbrot

mandelbrot: main.cpp
	$(CXX) $(CXXFLAGS) main.cpp -o mandelbrot

clean:
	rm -f mandelbrot

.PHONY: all clean
