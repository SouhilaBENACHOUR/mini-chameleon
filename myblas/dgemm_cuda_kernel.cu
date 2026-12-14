/**
 * @file dgemm_cuda_kernel.cu
 * @brief Naive CUDA kernel for dgemm: one thread per element of C.
 *        Column-major. tA/tB = 1 means transposed.
 */
#include <cuda_runtime.h>

__global__ void
dgemm_naive_kernel( int tA, int tB, int M, int N, int K,
                    double alpha, const double *A, int lda,
                    const double *B, int ldb,
                    double beta, double *C, int ldc )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if ( i < M && j < N ) {
        double sum = 0.;
        for ( int k = 0; k < K; k++ ) {
            double a = tA ? A[k + (size_t)i * lda] : A[i + (size_t)k * lda];
            double b = tB ? B[j + (size_t)k * ldb] : B[k + (size_t)j * ldb];
            sum += a * b;
        }
        C[i + (size_t)j * ldc] = alpha * sum + beta * C[i + (size_t)j * ldc];
    }
}

extern "C" void
dgemm_cuda_kernel_launch( int tA, int tB, int M, int N, int K,
                          double alpha, const double *A, int lda,
                          const double *B, int ldb,
                          double beta, double *C, int ldc )
{
    dim3 block( 16, 16 );
    dim3 grid( ( M + block.x - 1 ) / block.x, ( N + block.y - 1 ) / block.y );

    dgemm_naive_kernel<<< grid, block >>>( tA, tB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc );
    cudaDeviceSynchronize();
}
