#ifndef GEMM_H
#define GEMM_H

#include "globals.cuh"

__global__ void gemm(float* A, float* B, float* C);

__global__ void gemm_shared(float* A, float* B, float* C);

#endif