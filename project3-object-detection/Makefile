 # Makefile

NVCC     := nvcc
CXXFLAGS := -std=c++11

all: Proj3

Proj3: Proj3.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lpng

clean:
	rm -f Proj3
