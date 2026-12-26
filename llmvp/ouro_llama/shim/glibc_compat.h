/* Force-included into every C and C++ file of a bundle built on the rig (Ubuntu 26.04, glibc 2.43) for the 3060
 * (Debian 13, glibc 2.41). glibc 2.43 gave atan2f a new symbol version; a reference bound to it does not resolve on
 * 2.41. Bind the reference to the version every x86-64 glibc has. (sqrtf, the first such symbol, is handled by
 * -fno-math-errno, which lets the compiler inline it: dev/llama_bindings/RESULTS.md.) 2026-12-16.
 * The rest of that machine's recipe, -DGGML_NATIVE=OFF among it, is in ../build_bundle.py. */
#if defined(__linux__) && defined(__x86_64__)
__asm__(".symver atan2f,atan2f@GLIBC_2.2.5");
#endif
