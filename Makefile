NVCC ?= nvcc
ARCH ?= sm_75
BUILD_DIR ?= build
TARGET := $(BUILD_DIR)/visionprep
SOURCE := src/visionprep.cu

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	mkdir -p $(BUILD_DIR)
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=$(ARCH) -Xcompiler=-Wall,-Wextra,-Wpedantic $< -o $@

run: $(TARGET)
	mkdir -p proof
	python3 scripts/generate_dataset.py --output data/input --count 256 --width 128 --height 128 | tee proof/run.log
	nvidia-smi > proof/gpu_info.txt
	./$(TARGET) --input data/input --output data/output --operation all --device 0 | tee -a proof/run.log
	python3 scripts/verify_results.py --input data/input --output data/output --proof proof | tee -a proof/run.log

clean:
	rm -rf $(BUILD_DIR) data/input data/output
