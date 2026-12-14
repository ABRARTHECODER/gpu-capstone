
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <limits>

using namespace std;

const int K = 5;
const int FEATURES = 2;
const int MAX_ITER = 100;
const float TOLERANCE = 0.0001f;

struct Point {
    float x;
    float y;
};

float distanceSquared(Point a, Point b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

int main() {

    ifstream file("dataset/customer_features.csv");

    if (!file.is_open()) {
        cerr << "Error opening dataset!" << endl;
        return 1;
    }

    vector<Point> data;
    string line;

    getline(file, line); // Skip CSV header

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

    if (N == 0) {
        cerr << "No customer data found!" << endl;
        return 1;
    }

    cout << "CPU K-Means Customer Segmentation\n";
    cout << "Total customers: " << N << endl;
    cout << "Number of clusters: " << K << endl;

    // Initialize centroids using fixed customer indices
    vector<Point> centroids(K);

    int initialIndices[K] = {0, 40, 80, 120, 160};

    for (int i = 0; i < K; i++) {
        centroids[i] = data[initialIndices[i]];
    }

    vector<int> labels(N, -1);

    auto start = chrono::high_resolution_clock::now();

    int iterations = 0;

    for (int iter = 0; iter < MAX_ITER; iter++) {

        iterations = iter + 1;

        // Step 1: Assign customers to nearest centroid
        for (int i = 0; i < N; i++) {

            float minDistance = numeric_limits<float>::max();
            int bestCluster = 0;

            for (int j = 0; j < K; j++) {

                float dist = distanceSquared(
                    data[i], centroids[j]
                );

                if (dist < minDistance) {
                    minDistance = dist;
                    bestCluster = j;
                }
            }

            labels[i] = bestCluster;
        }

        // Step 2: Calculate new centroid positions
        vector<Point> newCentroids(K, {0.0f, 0.0f});
        vector<int> counts(K, 0);

        for (int i = 0; i < N; i++) {

            int cluster = labels[i];

            newCentroids[cluster].x += data[i].x;
            newCentroids[cluster].y += data[i].y;

            counts[cluster]++;
        }

        // Step 3: Update centroids and check convergence
        float maxShift = 0.0f;

        for (int j = 0; j < K; j++) {

            if (counts[j] > 0) {

                newCentroids[j].x /= counts[j];
                newCentroids[j].y /= counts[j];

                float shift = sqrt(
                    distanceSquared(
                        centroids[j],
                        newCentroids[j]
                    )
                );

                if (shift > maxShift) {
                    maxShift = shift;
                }

                centroids[j] = newCentroids[j];
            }
        }

        if (maxShift < TOLERANCE) {
            break;
        }
    }

    auto stop = chrono::high_resolution_clock::now();

    double elapsed = chrono::duration<double, milli>(
        stop - start
    ).count();

    // Save cluster assignments
    ofstream output("output/cpu_cluster_results.csv");

    output << "CustomerIndex,Cluster\n";

    for (int i = 0; i < N; i++) {
        output << i + 1 << "," << labels[i] + 1 << "\n";
    }

    output.close();

    // Save centroid positions
    ofstream centroidFile("output/cpu_centroids.csv");

    centroidFile << "Cluster,AnnualIncome,SpendingScore\n";

    for (int i = 0; i < K; i++) {

        centroidFile << i + 1 << ","
                     << centroids[i].x << ","
                     << centroids[i].y << "\n";
    }

    centroidFile.close();

    // Display results
    cout << "\nCPU Clustering Completed!\n";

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

    cout << "\nCPU Execution Time: "
         << elapsed << " milliseconds\n";

    cout << "\nResults saved successfully!\n";

    return 0;
}
