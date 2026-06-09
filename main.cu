#include <chrono>
#include <iostream>
#include <string>

#include "globals.cuh"
#include "utils.cuh"
#include "gemm.cuh"

using std::chrono::duration_cast;
using std::chrono::microseconds;
using std::chrono::steady_clock;
using std::clog;
using std::string;

int main(int argc, char** argv) {

    /*
    @brief GEMM w/ CUDA
    */

    float (*A)[KP];
    float (*B)[KM];
    float (*C)[KM];
    float (*C_ref)[KM];
    float* devA;
    float* devB;
    float* devC;

    // Create memory on host
    cudaMallocHost(&A, KN * KP * sizeof(float));
    cudaMallocHost(&B, KP * KM * sizeof(float));
    cudaMallocHost(&C, KN * KM * sizeof(float));
    cudaMallocHost(&C_ref, KN * KM * sizeof(float));

    // Initialize memory on host
    Init(A, B);

    // Calculate baseline
    GemmBaseline(&A[0][0], &B[0][0], &C_ref[0][0]);

    // Malloc on device
    cudaMalloc((float**)&devA, KN * KP * sizeof(float));
    cudaMalloc((float**)&devB, KP * KM * sizeof(float));
    cudaMalloc((float**)&devC, KN * KM * sizeof(float));

    // Move data to device
    cudaMemcpy(devA, A, KN * KP *sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, KP * KM *sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, KN * KM *sizeof(float));

    /*
    The idea here is that we have a grid that is let's say 1024 x 1024.
    Basically, each thread one output cell. This means we could do a 
    tile size of 16 x 16.
    */
    dim3 grid(64, 64);
    dim3 block(16, 16);
    auto begin = steady_clock::now();
    gemm_shared<<<grid, block>>>(devA, devB, devC);
    auto end = steady_clock::now();
    uint64_t run_time_us = duration_cast<microseconds>(end - begin).count();
    float gflops = 2 * float(KP) * KN * KM / (run_time_us * 1e3);
    clog << "Time: " << run_time_us * 1e-6 << " s\n";
    clog << "Perf: " << gflops << " GFlops\n";

    // Move data from device to host again
    cudaMemcpy(C, devC, KN * KM *sizeof(float), cudaMemcpyDeviceToHost);

    int pass = Diff(C_ref, C);

    if (!pass) clog << "CORRECT!\n";
    else clog << "INCORRECT\n";

}