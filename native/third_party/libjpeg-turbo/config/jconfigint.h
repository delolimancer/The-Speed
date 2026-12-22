/* libjpeg-turbo 3.1.2 internal configuration for oneocr_cli (hand-written from jconfigint.h.in). */
#define BUILD  "oneocr"
#ifdef _MSC_VER
#define HIDDEN
#define INLINE  __forceinline
#define THREAD_LOCAL  __declspec(thread)
#define HAVE_INTRIN_H
#else
#define HIDDEN  __attribute__((visibility("hidden")))
#define INLINE  inline __attribute__((always_inline))
#define THREAD_LOCAL  __thread
#define HAVE_BUILTIN_CTZL
#endif
#undef inline
#define PACKAGE_NAME  "libjpeg-turbo"
#define VERSION  "3.1.2"
#if defined(_WIN64) || defined(__LP64__) || defined(__aarch64__) || defined(__x86_64__)
#define SIZEOF_SIZE_T  8
#else
#define SIZEOF_SIZE_T  4
#endif
#if defined(_MSC_VER) && defined(HAVE_INTRIN_H)
#if (SIZEOF_SIZE_T == 8)
#define HAVE_BITSCANFORWARD64
#elif (SIZEOF_SIZE_T == 4)
#define HAVE_BITSCANFORWARD
#endif
#endif
#if defined(__has_attribute)
#if __has_attribute(fallthrough)
#define FALLTHROUGH  __attribute__((fallthrough));
#else
#define FALLTHROUGH
#endif
#else
#define FALLTHROUGH
#endif
#ifndef BITS_IN_JSAMPLE
#define BITS_IN_JSAMPLE  8
#endif
#undef C_ARITH_CODING_SUPPORTED
#undef D_ARITH_CODING_SUPPORTED
#undef WITH_SIMD
#if BITS_IN_JSAMPLE == 8
#define C_ARITH_CODING_SUPPORTED 1
#define D_ARITH_CODING_SUPPORTED 1
#endif
