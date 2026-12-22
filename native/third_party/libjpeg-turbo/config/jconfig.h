/* libjpeg-turbo 3.1.2 configuration for oneocr_cli: as OpenCV 5.1's bundled build (JPEG_LIB_VERSION 70, arithmetic
   coding), without SIMD (the SIMD routines give the same samples as the C ones). Written by hand from jconfig.h.in. */
#define JPEG_LIB_VERSION  70
#define LIBJPEG_TURBO_VERSION  3.1.2
#define LIBJPEG_TURBO_VERSION_NUMBER  3001002
#define C_ARITH_CODING_SUPPORTED 1
#define D_ARITH_CODING_SUPPORTED 1
#define MEM_SRCDST_SUPPORTED  1
#ifndef BITS_IN_JSAMPLE
#define BITS_IN_JSAMPLE  8
#endif
#ifdef _WIN32
#undef RIGHT_SHIFT_IS_UNSIGNED
#ifndef __RPCNDR_H__
typedef unsigned char boolean;
#endif
#define HAVE_BOOLEAN
#if !(defined(_BASETSD_H_) || defined(_BASETSD_H))
typedef short INT16;
typedef signed int INT32;
#endif
#define XMD_H
#endif
