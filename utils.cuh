#ifndef UTILS_CUH
#define UTILS_CUH

#include <iostream>
#include <random>
#include <chrono>
#include <vector>
#include <cmath>
#include <cstring>
#include <omp.h>

#include "globals.cuh"

using std::vector;

void Init(float A[KN][KP], float B[KP][KM]);

void Print(float A[KN][KP]);

void GemmBaseline(const float* A, const float* B, float* C);

int Diff(const float c1[KN][KM], const float c2[KN][KM]);

#endif