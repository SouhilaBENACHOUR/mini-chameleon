/**
 * @file dgetrf_omp.c
 *
 * @brief OpenMP implementation of the dgetrf (LU without pivoting).
 *        Fork-join version: the trailing update is split in column chunks.
 */
#include "myblas.h"
#include <assert.h>

int
dgetrf_omp( CBLAS_LAYOUT layout, int M, int N, double *A, int lda )
{
    int b   = myblas_getenv_value_int( "LU_BLOCKSIZE", 128 ); /* panel width */
    int nbc = myblas_getenv_value_int( "LU_CHUNK", 16 );     /* columns per task */
    int nbr = myblas_getenv_value_int( "LU_ROWCHUNK", 64 );  /* rows per task (trsm L21) */
    int k;
    int K = ( M < N ) ? M : N;

    if ( b < 1 )   b = 32;
    if ( nbc < 1 ) nbc = 64;
    if ( nbr < 1 ) nbr = 64;
    if ( layout != CblasColMajor ) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    for ( k = 0; k < K; k += b ) {
        int kb = ( K - k < b ) ? K - k : b;

        /* Factorize the diagonal block A(k,k) */
        dgetf2_vecto( CblasColMajor, kb, kb, A + lda * k + k, lda );

        /* L21 = A21 U11^{-1}: rows of A21 are independent, one row chunk per OpenMP iteration */
        if ( k + kb < M ) {
            int i;
            #pragma omp parallel for schedule(dynamic)
            for ( i = k + kb; i < M; i += nbr ) {
                int ib = ( M - i < nbr ) ? M - i : nbr;
                cblas_dtrsm( CblasColMajor, CblasRight, CblasUpper,
                             CblasNoTrans, CblasNonUnit,
                             ib, kb, 1.0,
                             A + lda * k + k, lda,
                             A + lda * k + i, lda );
            }
        }

        /* A22 = A22 - L21 * U12, one column chunk per OpenMP iteration */
        if ( k + kb < M && k + kb < N ) {
            int j;
            #pragma omp parallel for schedule(dynamic)
            for ( j = k + kb; j < N; j += nbc ) {
                int jb = ( N - j < nbc ) ? N - j : nbc;
                /* U12 = L11^{-1} A12, restricted to this column chunk */
                cblas_dtrsm( CblasColMajor, CblasLeft, CblasLower,
                             CblasNoTrans, CblasUnit,
                             kb, jb, 1.0,
                             A + lda * k + k, lda,
                             A + lda * j + k, lda );
                dgemm_seq( CblasColMajor, CblasNoTrans, CblasNoTrans,
                           M - k - kb, jb, kb, -1.0,
                           A + lda * k + ( k + kb ), lda,
                           A + lda * j + k, lda,
                           1.0,
                           A + lda * j + ( k + kb ), lda );
            }
        }
        else if ( k + kb < N ) {
            /* No trailing update (M <= k+kb < N): U12 = L11^{-1} A12 is still needed */
            cblas_dtrsm( CblasColMajor, CblasLeft, CblasLower,
                         CblasNoTrans, CblasUnit,
                         kb, N - k - kb, 1.0,
                         A + lda * k + k, lda,
                         A + lda * ( k + kb ) + k, lda );
        }
    }

    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgetrf_fct_t valid_dgetrf_omp __attribute__ ((unused)) = dgetrf_omp;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgetrf_omp;

/**
 * @brief Registration function
 */
void dgetrf_omp_init( void ) __attribute__( ( constructor ) );
void
dgetrf_omp_init( void )
{
    fct_dgetrf_omp.mpi    = 0;
    fct_dgetrf_omp.tiled  = 0;
    fct_dgetrf_omp.starpu = 0;
    fct_dgetrf_omp.name   = "omp";
    fct_dgetrf_omp.helper = "OpenMP implementation of the dgetrf";
    fct_dgetrf_omp.fctptr = dgetrf_omp;
    fct_dgetrf_omp.next   = NULL;

    register_fct( &fct_dgetrf_omp, ALGO_GETRF );
}
