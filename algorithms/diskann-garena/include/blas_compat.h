#pragma once

// DiskANN only needs the C BLAS/LAPACKE surface. Prefer MKL when it was
// discovered by CMake, otherwise use the portable system implementation.
#ifdef DISKANN_USE_MKL
#include <mkl.h>
#else
#if __has_include(<cblas.h>)
#include <cblas.h>
#elif __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#else
#error "A CBLAS development header is required"
#endif
#include <lapacke.h>
using MKL_INT = lapack_int;
inline void mkl_set_num_threads(int)
{
    // The portable backend is controlled by its own environment variables.
}
#endif
