
#include <iostream>
#include <fstream>
#include <vector>
#include <cuda_runtime.h>
#include <chrono>
using namespace std;

#define CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << cudaGetErrorString(err) << endl; \
        return 1; \
    } \
}

__global__ void matrixMultiply(double *A, double *B, double *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        double sum = 0;

        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];

        C[row * N + col] = sum;
    }
}

int main() {
    int sizes[] = {500, 1000, 1500};
    int repeats = 5;

    ofstream file("results/gpu_results.csv");
    file << "Matrix Size,Kernel Time (ms),Total GPU Time (ms)\n";

    for (int N : sizes) {
        size_t bytes = (size_t)N * N * sizeof(double);

        vector<double> A(N * N, 1.0);
        vector<double> B(N * N, 2.0);
        vector<double> C(N * N, 0.0);

        double *d_A, *d_B, *d_C;

        CHECK(cudaMalloc(&d_A, bytes));
        CHECK(cudaMalloc(&d_B, bytes));
        CHECK(cudaMalloc(&d_C, bytes));

        dim3 threads(16, 16);
        dim3 blocks((N + 15) / 16, (N + 15) / 16);

        // Warm-up
        CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

        matrixMultiply<<<blocks, threads>>>(d_A, d_B, d_C, N);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        double kernelTotal = 0;
        double totalTime = 0;

        for (int r = 0; r < repeats; r++) {
            cudaEvent_t start, stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));

            // Kernel-only measurement
            CHECK(cudaEventRecord(start));
            matrixMultiply<<<blocks, threads>>>(d_A, d_B, d_C, N);
            CHECK(cudaGetLastError());
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));

            float kernelMs;
            CHECK(cudaEventElapsedTime(&kernelMs, start, stop));
            kernelTotal += kernelMs;

            // Total measurement: transfers + kernel
            auto begin = chrono::steady_clock::now();

            CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

            matrixMultiply<<<blocks, threads>>>(d_A, d_B, d_C, N);
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());

            CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

            auto end = chrono::steady_clock::now();

            totalTime += chrono::duration<double, milli>(end - begin).count();

            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
        }

        double avgKernel = kernelTotal / repeats;
        double avgTotal = totalTime / repeats;

        cout << "Matrix: " << N << " x " << N << endl;
        cout << "Average Kernel Time: " << avgKernel << " ms" << endl;
        cout << "Average Total GPU Time: " << avgTotal << " ms" << endl;
        bool correct = true;

for (double value : C) {
    if (value != 2.0 * N) {
        correct = false;
        break;
    }
}

cout << "Result: " << C[0] << endl;
cout << "Verification: "
     << (correct ? "PASSED" : "FAILED") << endl << endl;
        file << N << "," << avgKernel << "," << avgTotal << "\n";

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }

    file.close();
    return 0;
}
