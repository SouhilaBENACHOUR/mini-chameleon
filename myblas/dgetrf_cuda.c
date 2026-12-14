/**
 * @file dgetrf_cuda.c
 * @brief CUDA version of the dgetrf (blocked LU without pivoting).
 *        A is a device pointer. Diagonal block is factorized on the host,
 *        the panel/row updates (dtrsm) and the trailing update (dgemm) use cuBLAS.
 */
#include "myblas.h"
#include <string.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifndef DGETRF_CUDA_NB
#define DGETRF_CUDA_NB 128
#endif

int
dgetrf_cuda( CBLAS_LAYOUT layout, int M, int N, double *A, int lda )
{
    const double one  =  1.;
    const double mone = -1.;
    int nb    = getenv("DGETRF_CUDA_NB") ? atoi( getenv("DGETRF_CUDA_NB") ) : DGETRF_CUDA_NB;
    int minMN = ( M < N ) ? M : N;
    int k;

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
        cublasGetMatrix( kb, kb, sizeof(double), Akk, lda, hdiag, kb );
        dgetrf_seq( CblasColMajor, kb, kb, hdiag, kb );
        cublasSetMatrix( kb, kb, sizeof(double), hdiag, kb, Akk, lda );

        /* 2. column panel: A21 <- A21 * U11^-1 */
        if ( mrest > 0 ) {
            cublasDtrsm( my_cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                         CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, mrest, kb, &one,
                         Akk, lda, Akk + kb, lda );
        }

        /* 3. row panel: A12 <- L11^-1 * A12 */
        if ( nrest > 0 ) {
            cublasDtrsm( my_cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                         CUBLAS_OP_N, CUBLAS_DIAG_UNIT, kb, nrest, &one,
                         Akk, lda, Akk + (size_t)kb * lda, lda );
        }

        /* 4. trailing update: A22 <- A22 - A21 * A12 */
        if ( ( mrest > 0 ) && ( nrest > 0 ) ) {
            cublasDgemm( my_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, mrest, nrest, kb, &mone,
                         Akk + kb, lda, Akk + (size_t)kb * lda, lda, &one,
                         Akk + kb + (size_t)kb * lda, lda );
        }
    }

    cudaDeviceSynchronize();
    free( hdiag );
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
