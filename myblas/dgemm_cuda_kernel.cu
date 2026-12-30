/**
 * @file dgemm_cuda_kernel.cu
 * @brief CUDA dgemm, column-major. tA/tB = 1 means transposed.
 *        Default: tiled kernel with shared memory (TILE_WIDTH x TILE_WIDTH).
 *        Set DGEMM_CUDA_NAIVE=1 in the environment to use the naive kernel.
 */
#include <cuda_runtime.h>
#include <stdlib.h>

#ifndef TILE_WIDTH
#define TILE_WIDTH 16
#endif

/* Naive kernel: one thread per element of C, reads global memory only. */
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

/* Tiled kernel: each block computes a TILE_WIDTH x TILE_WIDTH tile of C.
 * threadIdx.x runs along the rows of C (contiguous in column-major).
 * As is stored as As[k][i] and Bs as Bs[k][j]; the tile loads are written so
 * that neighbouring threads (threadIdx.x) read neighbouring addresses in
 * global memory, whatever tA / tB is. The +1 avoids shared memory bank
 * conflicts during the transposed stores. */
__global__ void
dgemm_tiled_kernel( int tA, int tB, int M, int N, int K,
                    double alpha, const double *A, int lda,
                    const double *B, int ldb,
                    double beta, double *C, int ldc )
{
    __shared__ double As[TILE_WIDTH][TILE_WIDTH + 1];
    __shared__ double Bs[TILE_WIDTH][TILE_WIDTH + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int i0 = blockIdx.x * TILE_WIDTH;
    int j0 = blockIdx.y * TILE_WIDTH;
    int i  = i0 + tx;
    int j  = j0 + ty;

    double sum = 0.;

    for ( int k0 = 0; k0 < K; k0 += TILE_WIDTH ) {
        /* Tile of A: As[k][i] */
        if ( !tA ) {
            int ii = i0 + tx, kk = k0 + ty;
            As[ty][tx] = ( ii < M && kk < K ) ? A[ii + (size_t)kk * lda] : 0.;
        }
        else {
            int kk = k0 + tx, ii = i0 + ty;
            As[tx][ty] = ( ii < M && kk < K ) ? A[kk + (size_t)ii * lda] : 0.;
        }

        /* Tile of B: Bs[k][j] */
        if ( !tB ) {
            int kk = k0 + tx, jj = j0 + ty;
            Bs[tx][ty] = ( kk < K && jj < N ) ? B[kk + (size_t)jj * ldb] : 0.;
        }
        else {
            int jj = j0 + tx, kk = k0 + ty;
            Bs[ty][tx] = ( kk < K && jj < N ) ? B[jj + (size_t)kk * ldb] : 0.;
        }

        __syncthreads();

        for ( int k = 0; k < TILE_WIDTH; k++ ) {
            sum += As[k][tx] * Bs[k][ty];
        }

        __syncthreads();
    }

    if ( i < M && j < N ) {
        C[i + (size_t)j * ldc] = alpha * sum + beta * C[i + (size_t)j * ldc];
    }
}

extern "C" void
dgemm_cuda_kernel_launch( int tA, int tB, int M, int N, int K,
                          double alpha, const double *A, int lda,
                          const double *B, int ldb,
                          double beta, double *C, int ldc )
{
    if ( getenv( "DGEMM_CUDA_NAIVE" ) != NULL ) {
        dim3 block( 16, 16 );
        dim3 grid( ( M + block.x - 1 ) / block.x, ( N + block.y - 1 ) / block.y );
        dgemm_naive_kernel<<< grid, block >>>( tA, tB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc );
    }
    else {
        dim3 block( TILE_WIDTH, TILE_WIDTH );
        dim3 grid( ( M + TILE_WIDTH - 1 ) / TILE_WIDTH, ( N + TILE_WIDTH - 1 ) / TILE_WIDTH );
        dgemm_tiled_kernel<<< grid, block >>>( tA, tB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc );
    }
    cudaDeviceSynchronize();
}
