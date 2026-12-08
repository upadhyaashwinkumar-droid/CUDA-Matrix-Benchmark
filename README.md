# CUDA Matrix Multiplication & CPU vs GPU Benchmark

A C++ and CUDA project that implements matrix multiplication on the CPU and NVIDIA GPU, measures their execution times, and compares their performance using Python visualizations.

## Project Overview

This project explores how parallel computing using CUDA can accelerate computationally intensive tasks.

It implements:
- CPU-based matrix multiplication using C++.
- GPU-based matrix multiplication using NVIDIA CUDA.
- Performance benchmarking across different matrix sizes.
- CPU vs GPU execution-time comparison.
- Speedup calculation and performance visualization using Python.

## Technologies Used

- **C++** – CPU matrix multiplication and benchmarking.
- **NVIDIA CUDA C++** – GPU parallel computation.
- **Python** – Result analysis and visualization.
- **Matplotlib** – Graph generation.
- **CSV** – Benchmark result storage.

## Project Structure

```text
CUDA-Matrix-Benchmark/
│
├── src/
│   ├── cpu_matrix.cpp
│   ├── cpu_benchmark.cpp
│   └── gpu_matrix.cu
│
├── python/
│   ├── compare_results.py
│   ├── plot_results.py
│   └── speedup_graph.py
│
├── results/
│   ├── cpu_results.csv
│   ├── gpu_results.csv
│   ├── performance_comparison.png
│   └── speedup_graph.png
│
├── requirements.txt
└── README.md
```

## Hardware and Software

**Test system**
- CPU: Intel Core i7-14700HX
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU (8 GB)
- CUDA Toolkit: 13.4
- Operating System: Windows 11

## Benchmark Results

The project benchmarks three matrix sizes: 500 × 500, 1000 × 1000, and 1500 × 1500.

| Matrix Size | CPU Time (ms) | GPU Total Time (ms) | Speedup |
|---|---:|---:|---:|
| 500 × 500 | 111.002 | 2.995 | 37.07× |
| 1000 × 1000 | 1125.830 | 14.820 | 75.97× |
| 1500 × 1500 | 4645.780 | 45.212 | 102.75× |

*These are observed benchmark results from the test system. Actual results may vary.*

### Performance Comparison

![CPU vs GPU Performance](results/performance_comparison.png)

### GPU Speedup

![GPU Speedup Graph](results/speedup_graph.png)

## Benchmark Methodology

- Each matrix size is tested with one warm-up run.
- Five measured runs are performed for each size.
- The average execution time is calculated.
- CUDA events are used to measure GPU kernel execution time.
- GPU total time includes host-to-device memory transfers, kernel execution, synchronization, and device-to-host transfer.
- GPU memory buffers are allocated before the timed measurements.

**Timing note:** CPU time measures the CPU multiplication function, while GPU total time includes data transfers and computation. Therefore, the measurements have different timing scopes and should be interpreted as preliminary performance comparisons, not a perfectly controlled CPU-versus-GPU comparison.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/upadhyaashwinkumar-droid/CUDA-Matrix-Benchmark.git
cd CUDA-Matrix-Benchmark
```

### 2. Compile and run CPU benchmark

Using an x64 Native Tools Command Prompt for Visual Studio:

```bash
cl /EHsc /O2 src\cpu_benchmark.cpp /Fe:cpu_benchmark.exe
cpu_benchmark.exe
```

### 3. Compile and run CUDA benchmark

Make sure NVIDIA CUDA Toolkit is installed and `nvcc` is available.

```bash
nvcc src\gpu_matrix.cu -o gpu_matrix.exe
gpu_matrix.exe
```

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 5. Generate comparisons and graphs

Run these commands from the project root:

```bash
python python\compare_results.py
python python\plot_results.py
python python\speedup_graph.py
```

The benchmark results are stored in the `results/` directory.

## Concepts Learned

- Matrix multiplication
- CPU computation
- GPU parallel processing
- CUDA kernels
- CUDA thread and block indexing
- GPU memory allocation and data transfer
- CUDA events and execution-time measurement
- Performance benchmarking
- Python data visualization

## Future Improvements

- Implement tiled matrix multiplication using shared memory.
- Optimize memory access patterns.
- Compare different CUDA block and thread configurations.
- Benchmark larger matrix sizes.
- Compare performance with optimized libraries such as cuBLAS.

## Author

**Ashwin Upadhya**

GitHub: [@upadhyaashwinkumar-droid](https://github.com/upadhyaashwinkumar-droid)
