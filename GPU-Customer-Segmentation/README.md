
# GPU-Accelerated Customer Segmentation Using CUDA

## 1. Project Overview

This project implements customer segmentation using the
K-Means clustering algorithm with CUDA C++.

The main objective is to demonstrate how GPU parallel
processing can accelerate customer clustering compared
with a CPU implementation.

## 2. Technologies Used

- CUDA C++
- NVIDIA Tesla T4 GPU
- Python
- Pandas
- NumPy
- Matplotlib
- Google Colab

## 3. Dataset

The Mall Customers dataset contains 200 customer records.

Features used:
- Annual Income
- Spending Score

A synthetic benchmark dataset of 100,000 rows was also
created by repeating the original records 500 times.

## 4. Algorithm

K-Means clustering divides customers into five clusters.

Steps:
1. Initialize five centroids.
2. Calculate distances between customers and centroids.
3. Assign customers to the nearest centroid.
4. Calculate new centroid positions.
5. Repeat until convergence.

## 5. GPU Implementation

CUDA kernels are used for:
- Parallel customer assignment.
- Parallel cluster accumulation using atomicAdd.
- Centroid updates on the GPU.

## 6. CPU and GPU Results

Original dataset:
- 200 customers
- 5 clusters
- CPU and GPU assignments matched 200/200.

Synthetic benchmark:
- 100,000 records
- CPU median: 4.35965 ms
- GPU median: 2.02256 ms
- Preliminary GPU speedup: 2.16x

The benchmark uses repeated observations and should
not be interpreted as 100,000 independent customers.

## 7. Project Structure

GPU-Customer-Segmentation/
- src/
- dataset/
- output/
- screenshots/
- presentation/
- README.md

## 8. Compilation

Compile CPU:

g++ -O2 src/cpu_kmeans.cpp -o cpu_kmeans

Compile CUDA:

nvcc -O2 src/gpu_kmeans.cu -o gpu_kmeans

## 9. Execution

Run CPU:

./cpu_kmeans

Run GPU:

./gpu_kmeans

## 10. Conclusion

The project demonstrates how CUDA GPU parallelism
can be applied to customer segmentation.

The CPU and GPU implementations produced matching
cluster assignments on the original dataset.

The larger synthetic benchmark showed a preliminary
GPU performance advantage.

## 11. Development Environment

Developed and tested using Google Colab with
an NVIDIA Tesla T4 GPU and CUDA 13.0.
