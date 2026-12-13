/* The driver and both CUDA modules must agree on the packed layouts.
   The edition 3 draft and the attention-only build select their own. */
#ifndef DF_PACK_H
#define DF_PACK_H

#if !defined(DF_ED3) && !defined(DF_PACKED_QSA) && !defined(DF_PACKED)
#define DF_PACKED 1
#endif
#if defined(DF_PACKED) && !defined(DF_PACKED_QSA)
#define DF_PACKED_QSA 1
#endif
#if defined(DF_PACKED) && !defined(DF_ED3)
#define DF_PACKED_EXPERT 1
#endif

#endif
