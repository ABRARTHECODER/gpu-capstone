
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <limits>
#include <cuda_runtime.h>

using namespace std;

const int K = 5;
const int MAX_ITER = 100;
const float TOLERANCE = 0.0001f;

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        cerr << "CUDA Error: " << cudaGetErrorString(err)     \
             << " at line " << __LINE__ << endl;              \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

struct Point {
    float x;
    float y;
};

// GPU kernel 1: Assign each customer to nearest centroid
__global__ void assignClusters(
    Point* data,
    Point* centroids,
    int* labels,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {

        float minDist = 3.402823466e+38F;
        int bestCluster = 0;

        for (int j = 0; j < K; j++) {

            float dx = data[i].x - centroids[j].x;
            float dy = data[i].y - centroids[j].y;

            float dist = dx * dx + dy * dy;

            if (dist < minDist) {
                minDist = dist;
                bestCluster = j;
            }
        }

        labels[i] = bestCluster;
    }
}

// GPU kernel 2: Accumulate customer values per cluster
__global__ void accumulateClusters(
    Point* data,
    int* labels,
    float* sumsX,
    float* sumsY,
    int* counts,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {

        int cluster = labels[i];

        atomicAdd(&sumsX[cluster], data[i].x);
        atomicAdd(&sumsY[cluster], data[i].y);
        atomicAdd(&counts[cluster], 1);
    }
}

// GPU kernel 3: Update centroid positions
__global__ void updateCentroids(
    Point* centroids,
    float* sumsX,
    float* sumsY,
    int* counts,
    float* shifts
) {
    int j = threadIdx.x;

    if (j < K) {

        if (counts[j] > 0) {

            float newX = sumsX[j] / counts[j];
            float newY = sumsY[j] / counts[j];

            float dx = newX - centroids[j].x;
            float dy = newY - centroids[j].y;

            shifts[j] = sqrtf(dx * dx + dy * dy);

            centroids[j].x = newX;
            centroids[j].y = newY;
        }
        else {
            shifts[j] = 0.0f;
        }
    }
}

int main() {

    ifstream file("dataset/customer_features.csv");

    if (!file.is_open()) {
        cerr << "Cannot open dataset!" << endl;
        return 1;
    }

    vector<Point> data;
    string line;

    getline(file, line);

    float x, y;

    while (file >> x) {

        if (file.peek() == ',') {
            file.ignore();
        }

        if (file >> y) {
            data.push_back({x, y});
        }
    }

    file.close();

    int N = data.size();

    if (N == 0 || N < 161) {
        cerr << "Invalid dataset size!" << endl;
        return 1;
    }

    cout << "CUDA GPU K-Means Customer Segmentation\n";
    cout << "Total customers: " << N << endl;
    cout << "Number of clusters: " << K << endl;

    // Initialize centroids using the same indices as CPU
    vector<Point> centroids(K);

    int initialIndices[K] = {0, 40, 80, 120, 160};

    for (int i = 0; i < K; i++) {
        centroids[i] = data[initialIndices[i]];
    }

    // GPU memory
    Point *d_data, *d_centroids;
    int *d_labels, *d_counts;

    float *d_sumsX, *d_sumsY, *d_shifts;

    size_t dataSize = N * sizeof(Point);
    size_t centroidSize = K * sizeof(Point);

    CUDA_CHECK(cudaMalloc((void**)&d_data, dataSize));
    CUDA_CHECK(cudaMalloc((void**)&d_centroids, centroidSize));

    CUDA_CHECK(cudaMalloc((void**)&d_labels, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_counts, K * sizeof(int)));

    CUDA_CHECK(cudaMalloc((void**)&d_sumsX, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_sumsY, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_shifts, K * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_data, data.data(), dataSize,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_centroids, centroids.data(), centroidSize,
        cudaMemcpyHostToDevice
    ));

    auto start = chrono::high_resolution_clock::now();

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    int iterations = 0;

    vector<float> shifts(K);

    // K-Means iterations
    for (int iter = 0; iter < MAX_ITER; iter++) {

        iterations = iter + 1;

        // Clear accumulation arrays
        CUDA_CHECK(cudaMemset(d_sumsX, 0, K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sumsY, 0, K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_counts, 0, K * sizeof(int)));

        // Kernel 1: Assign customers
        assignClusters<<<blocks, threads>>>(
            d_data, d_centroids, d_labels, N
        );

        CUDA_CHECK(cudaGetLastError());

        // Kernel 2: Accumulate cluster data
        accumulateClusters<<<blocks, threads>>>(
            d_data, d_labels,
            d_sumsX, d_sumsY, d_counts, N
        );

        CUDA_CHECK(cudaGetLastError());

        // Kernel 3: Update centroids
        updateCentroids<<<1, K>>>(
            d_centroids,
            d_sumsX, d_sumsY,
            d_counts, d_shifts
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            shifts.data(), d_shifts,
            K * sizeof(float),
            cudaMemcpyDeviceToHost
        ));

        float maxShift = 0.0f;

        for (int j = 0; j < K; j++) {
            if (shifts[j] > maxShift) {
                maxShift = shifts[j];
            }
        }

        if (maxShift < TOLERANCE) {
            break;
        }
    }

    // Copy final results to CPU
    vector<int> labels(N);

    CUDA_CHECK(cudaMemcpy(
        labels.data(), d_labels,
        N * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        centroids.data(), d_centroids,
        centroidSize,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    auto stop = chrono::high_resolution_clock::now();

    double elapsed = chrono::duration<double, milli>(
        stop - start
    ).count();

    // Save cluster assignments
    ofstream output("output/gpu_cluster_results.csv");

    output << "CustomerIndex,Cluster\n";

    for (int i = 0; i < N; i++) {
        output << i + 1 << "," << labels[i] + 1 << "\n";
    }

    output.close();

    // Save centroids
    ofstream centroidFile("output/gpu_centroids.csv");

    centroidFile << "Cluster,AnnualIncome,SpendingScore\n";

    for (int i = 0; i < K; i++) {

        centroidFile << i + 1 << ","
                     << centroids[i].x << ","
                     << centroids[i].y << "\n";
    }

    centroidFile.close();

    cout << "\nGPU Clustering Completed!\n";
    cout << "Iterations: " << iterations << endl;

    cout << "\nCluster Details:\n";

    for (int j = 0; j < K; j++) {

        int count = 0;

        for (int i = 0; i < N; i++) {
            if (labels[i] == j) {
                count++;
            }
        }

        cout << "Cluster " << j + 1
             << ": " << count << " customers\n";
    }

    cout << "\nGPU Execution Time: "
         << elapsed << " milliseconds\n";

    cout << "\nResults saved successfully!\n";

    // Free GPU memory
    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_sumsX));
    CUDA_CHECK(cudaFree(d_sumsY));
    CUDA_CHECK(cudaFree(d_shifts));

    return 0;
}
