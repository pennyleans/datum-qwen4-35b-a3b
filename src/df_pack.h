/* The driver and both CUDA modules must agree on the packed layouts.
   An explicit attention-only build leaves the expert layout unchanged. */
#ifndef DF_PACK_H
#define DF_PACK_H

#if !defined(DF_PACKED_QSA) && !defined(DF_PACKED)
#define DF_PACKED 1
#endif
#ifdef DF_PACKED
#ifndef DF_PACKED_QSA
#define DF_PACKED_QSA 1
#endif
#define DF_PACKED_EXPERT 1
#endif

#endif
