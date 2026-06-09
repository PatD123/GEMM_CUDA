#include "utils.cuh"

using std::clog;
using std::endl;
using std::chrono::steady_clock;
using std::vector;

void Init(float A[KN][KP], float B[KP][KM]) {
  clog << "Problem size: " << KN << " x " << KP << " x " <<  KM << endl;

  std::default_random_engine generator(steady_clock::now().time_since_epoch().count());
  std::uniform_real_distribution<float> distribution(0.f, 1.f);

  clog << "Initialize matrices a and b\n";
  for (int i = 0; i < KN; ++i) {
    for (int k = 0; k < KP; ++k) {
      A[i][k] = distribution(generator);
    }
  }
  for (int k = 0; k < KP; ++k) {
    for (int j = 0; j < KM; ++j) {
      B[k][j] = distribution(generator);
    }
  }
}

void Print(float A[KN][KP]) {
    for(int i = 0; i<KN; i++) {
        for(int j = 0; j<KP; j++) {
            printf("%f ", A[i][j]);
        }
        printf("\n");
    }
}

void GemmBaseline(const float* A, const float* B, float* C) {
#pragma omp parallel for
    for (int i = 0; i < KN; ++i) {
      for(int k = 0; k < KP; ++k) {
        for(int j = 0; j < KM; ++j) {
          C[i * KM + j] += A[i * KP + k] * B[k * KM + j];
        }
      }
    }
}

int Diff(const float c1[KN][KM], const float c2[KN][KM]) {
  double diff = 0.;
  auto square = [](double x) -> double { return x * x; };
  for (int i = 0; i < KN; ++i) {
    for (int j = 0; j < KM; ++j) {
      diff += square(double(c1[i][j]) - c2[i][j]);
    }
  }
  diff /= KN * KM;
  if (! std::isfinite(diff) || diff > 1e-5) {
    clog << "Diff: " << diff << endl;
    return 1;
  }
  return 0;
}