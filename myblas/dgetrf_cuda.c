/**
 * @file dgetrf_cuda.c
 * @brief CUDA version of the dgetrf (blocked LU without pivoting).
 *        A is a device pointer. Diagonal block is factorized on the host,
 *        the panel/row updates (dtrsm) and the trailing update (dgemm) use cuBLAS.
 *        Env: DGETRF_CUDA_NB (block size), DGETRF_CUDA_PROFILE (time per phase).
 */
#define _POSIX_C_SOURCE 199309L
#include "myblas.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifndef DGETRF_CUDA_NB
#define DGETRF_CUDA_NB 128
#endif

/* Same prototype as in dgemm_cuda.c */
int dgemm_cuda( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB,
                const int M, const int N, const int K, const double alpha,
                const double *A, const int lda, const double *B, const int ldb,
                const double beta, double *C, const int ldc );

/* Trailing update C <- beta*C + alpha*A*B, with our own kernel or with cuBLAS */
static void
gemm_update( int own, int m, int n, int k, const double *alpha,
             const double *A, int lda, const double *B, int ldb,
             const double *beta, double *C, int ldc )
{
    if ( own ) {
        dgemm_cuda( CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc );
    }
    else {
        cublasDgemm( my_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc );
    }
}

static double
wtime( void )
{
    struct timespec t;
    clock_gettime( CLOCK_MONOTONIC, &t );
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int
dgetrf_cuda( CBLAS_LAYOUT layout, int M, int N, double *A, int lda )
{
    const double one  =  1.;
    const double mone = -1.;
    int nb    = getenv("DGETRF_CUDA_NB") ? atoi( getenv("DGETRF_CUDA_NB") ) : DGETRF_CUDA_NB;
    int prof  = ( getenv("DGETRF_CUDA_PROFILE") != NULL );
    int use_own = ( getenv("DGETRF_CUDA_GEMM") && !strcmp( getenv("DGETRF_CUDA_GEMM"), "cuda" ) );
    int minMN = ( M < N ) ? M : N;
    int k;
    double t0 = 0., t_diag = 0., t_trsm = 0., t_gemm = 0.;

#define TIC() do { if ( prof ) { cudaDeviceSynchronize(); t0 = wtime(); } } while (0)
#define TOC( x ) do { if ( prof ) { cudaDeviceSynchronize(); (x) += wtime() - t0; } } while (0)

    if ( layout != CblasColMajor ) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    double *hdiag = malloc( sizeof(double) * nb * nb );

    for ( k = 0; k < minMN; k += nb ) {
        int     kb    = ( nb < minMN - k ) ? nb : ( minMN - k );
        int     mrest = M - k - kb;
        int     nrest = N - k - kb;
        double *Akk   = A + k + (size_t)k * lda;

        /* 1. diagonal block: GPU -> CPU, LU, CPU -> GPU */
        TIC();
        cublasGetMatrix( kb, kb, sizeof(double), Akk, lda, hdiag, kb );
        dgetrf_seq( CblasColMajor, kb, kb, hdiag, kb );
        cublasSetMatrix( kb, kb, sizeof(double), hdiag, kb, Akk, lda );
        TOC( t_diag );

        /* 2. column panel and 3. row panel */
        TIC();
        if ( mrest > 0 ) {
            cublasDtrsm( my_cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                         CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, mrest, kb, &one,
                         Akk, lda, Akk + kb, lda );
        }
        if ( nrest > 0 ) {
            cublasDtrsm( my_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                         CUBLAS_OP_N, CUBLAS_DIAG_UNIT, kb, nrest, &one,
                         Akk, lda, Akk + (size_t)kb * lda, lda );
        }
        TOC( t_trsm );

        /* 4. trailing update: A22 <- A22 - A21 * A12 */
        TIC();
        if ( ( mrest > 0 ) && ( nrest > 0 ) ) {
            gemm_update( use_own, mrest, nrest, kb, &mone,
                         Akk + kb, lda, Akk + (size_t)kb * lda, lda, &one,
                         Akk + kb + (size_t)kb * lda, lda );
        }
        TOC( t_gemm );
    }

    cudaDeviceSynchronize();
    free( hdiag );

    if ( prof ) {
        fprintf( stderr, "dgetrf_cuda profile nb=%d: diag %.4f s, trsm %.4f s, gemm %.4f s\n",
                 nb, t_diag, t_trsm, t_gemm );
    }
    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgetrf_fct_t valid_dgetrf_cuda __attribute__ ((unused)) = dgetrf_cuda;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgetrf_cuda;

/**
 * @brief Registration function
 */
void dgetrf_cuda_init( void ) __attribute__( ( constructor ) );
void
dgetrf_cuda_init( void )
{
    memset( &fct_dgetrf_cuda, 0, sizeof( fct_list_t ) );
    fct_dgetrf_cuda.cuda   = 1;
    fct_dgetrf_cuda.tiled  = 0;
    fct_dgetrf_cuda.name   = "cuda";
    fct_dgetrf_cuda.helper = "CUDA implementation of the dgetrf";
    fct_dgetrf_cuda.fctptr = dgetrf_cuda;
    fct_dgetrf_cuda.next   = NULL;

    register_fct( &fct_dgetrf_cuda, ALGO_GETRF );
}
