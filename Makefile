NVCC      ?= nvcc
ARCH      ?= native
NVCCFLAGS ?= -O3 -arch=$(ARCH)

TARGET = reduction_benchmark
SRC    = src/reduction_benchmark.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: $(TARGET)
	./$(TARGET) | tee results/output.txt

clean:
	rm -f $(TARGET)

.PHONY: all run clean
