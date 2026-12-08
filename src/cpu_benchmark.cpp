
#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
using namespace std;
using namespace chrono;

void multiply(const vector<double>& A, const vector<double>& B,
              vector<double>& C, int N) {
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
}

int main() {
    int sizes[] = {500, 1000, 1500};

    ofstream file("results/cpu_results.csv");
    file << "Matrix Size,CPU Time (ms)\n";

    for (int N : sizes) {
        vector<double> A(N * N, 1.0);
        vector<double> B(N * N, 2.0);
        vector<double> C(N * N, 0.0);

        // Warm-up run
        multiply(A, B, C, N);

        double total = 0;

        // Five measured runs
        for (int r = 0; r < 5; r++) {
            auto start = steady_clock::now();

            multiply(A, B, C, N);

            auto stop = steady_clock::now();
            total += duration<double, milli>(stop - start).count();
        }

        double average = total / 5;

        file << N << "," << average << "\n";

        cout << "Matrix: " << N << " x " << N << endl;
        cout << "Average CPU Time: " << average << " ms" << endl;
        cout << "Result: " << C[0] << endl << endl;
    }

    file.close();
    return 0;
}
