# GPU-Accelerated Customer Segmentation Using CUDA

## Project Overview

This project implements customer segmentation using the **K-Means clustering algorithm** with CUDA C++ and GPU parallel processing.

The main objective is to compare CPU-based and GPU-based implementations and demonstrate how NVIDIA GPU computing can accelerate data processing tasks.

The project uses customer income and spending score data to divide customers into five meaningful clusters.

## Objectives

- Implement K-Means clustering using C++.
- Develop a parallel K-Means implementation using CUDA.
- Understand GPU memory management and parallel execution.
- Compare CPU and GPU execution performance.
- Visualize customer segments using Python.

## Technologies Used

- C++
- CUDA C++
- NVIDIA Tesla T4 GPU
- Python
- Pandas
- NumPy
- Matplotlib
- Google Colab

## Dataset

The project uses the Mall Customers dataset.

**Original dataset:**
- Total customers: 200
- Features: Annual Income and Spending Score
- Number of clusters: 5

A larger synthetic benchmark dataset containing 100,000 records was also created by repeating the original dataset 500 times.

## Project Implementation

### 1. CPU Implementation

The K-Means algorithm is implemented using C++ to perform customer clustering on the CPU.

### 2. GPU Implementation

CUDA C++ is used to accelerate clustering using GPU parallel processing.

The GPU implementation includes:

- Parallel customer-to-centroid distance calculations.
- Parallel customer cluster assignments.
- Atomic operations using `atomicAdd()`.
- GPU-based centroid accumulation and updates.

### 3. Visualization

Python and Matplotlib are used to visualize customer distributions and cluster centroids.

## CPU vs GPU Performance

The following results were obtained using the 100,000-record synthetic benchmark on Google Colab.

| Metric | CPU | NVIDIA T4 GPU |
|---|---:|---:|
| Median execution time | 4.35965 ms | 2.02256 ms |
| Iterations | 5 | 5 |

**Preliminary GPU speedup: 2.16x**

The benchmark uses repeated observations from the original dataset and is intended for computational performance testing, not as a dataset of 100,000 independent customers.

For the original 200-customer dataset, both implementations produced identical cluster assignments.

## Results

- Successfully implemented CPU K-Means.
- Successfully implemented CUDA GPU K-Means.
- Identified five customer clusters.
- Verified 200 out of 200 matching customer assignments.
- Generated customer segmentation visualizations.
- Compared CPU and GPU performance.

## Project Structure

```text
GPU-Customer-Segmentation/
│
├── src/
│   ├── cpu_kmeans.cpp
│   └── gpu_kmeans.cu
│
├── dataset/
│   ├── Mall_Customers.csv
│   └── customer_features.csv
│
├── output/
│   ├── cpu_cluster_results.csv
│   ├── gpu_cluster_results.csv
│   ├── cpu_centroids.csv
│   ├── gpu_centroids.csv
│   ├── performance_results.csv
│   ├── customer_segmentation.png
│   └── performance_comparison.png
│
├── screenshots/
│
└── README.md
```

## How to Run

The project was developed and tested using Google Colab with an NVIDIA Tesla T4 GPU and CUDA.

**Compile the CPU program:**

```bash
g++ -O2 src/cpu_kmeans.cpp -o cpu_kmeans
```

**Compile the CUDA program:**

```bash
nvcc -O2 src/gpu_kmeans.cu -o gpu_kmeans
```

**Execute CPU implementation:**

```bash
./cpu_kmeans
```

**Execute GPU implementation:**

```bash
./gpu_kmeans
```

Python libraries required for visualization:

```bash
pip install pandas numpy matplotlib
```

## Conclusion

This project demonstrates the application of GPU parallel computing to customer segmentation.

By implementing K-Means using both CPU and CUDA GPU processing, the project explores parallel execution, GPU memory operations, and performance comparison.

The results demonstrate that GPU acceleration can provide performance benefits for larger computational workloads, while CPU execution can remain more efficient for smaller datasets.

## Author

**Mohamed Abrar M**

B.Tech – Artificial Intelligence and Data Science

GPU Capstone Project – CUDA at Scale for the Enterprise

Developed using Google Colab and NVIDIA CUDA.
