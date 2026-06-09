#include "gemm.cuh"

__global__ void gemm(float* A, float* B, float* C)
{

    /*
    GEMM kernel to compute multiplication between two matrices.
    */

    // Get the output pixel that this thread is supposed to
    // be working on.
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;


    // Mat Mul
    float sum = 0.0;
    for(int k = 0; k<KP; k++) {
        sum += A[r * KP + k] * B[k * KM + c];
    }

    // Write back to our specific element.
    C[r * KM + c] = sum;

}

__global__ void gemm_shared(float* A, float* B, float* C)
{

    /*
    GEMM kernel to compute multiplication between two matrices.
    */

    // Initialize shared memory
    __shared__ float shd_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float shd_B[TILE_WIDTH][TILE_WIDTH];

    // Get the output pixel that this thread is supposed to
    // be working on.
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0;

    for(int l = 0; l < KN / TILE_WIDTH; l++) {
        shd_A[threadIdx.y][threadIdx.x] = A[r * KP + l * TILE_WIDTH + threadIdx.x];
        shd_B[threadIdx.y][threadIdx.x] = B[(l * TILE_WIDTH + threadIdx.y) * KM + c];

        __syncthreads();

        // Mat Mul
        for(int k = 0; k<TILE_WIDTH; k++) {
            sum += shd_A[threadIdx.y][k] * shd_B[k][threadIdx.x];
        }

        __syncthreads();
    }

    // Write back to our specific element.
    C[r * KM + c] = sum;

}