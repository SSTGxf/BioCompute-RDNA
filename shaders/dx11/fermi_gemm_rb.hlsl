// F4-F8 and every Catalyst candidate: register-blocked GEMM template.
//
//   BM x BN outputs per group, staged through shared memory in BK slices.
//   Each thread owns TM x TN outputs at a strided mapping (rows ty + i*TY, cols tx + j*TX):
//   neighbouring threads touch neighbouring shared words (broadcast or conflict-free on the
//   32 four-byte banks of GF110) and neighbouring C columns (coalesced stores).
//   A is stored k-major (transposed) in shared memory; PAD words per row break bank conflicts
//   of the transposing stores.
//
//   VEC     1: Load4 (16-byte) global reads where the row is aligned, guarded fallback otherwise
//   UNROLL  1: fully unroll the BK accumulation loop
//   DBUF    1: double-buffered shared tiles with register prefetch, one barrier per K slice
//
// Constraints checked by the host before compiling (fermi_kernels.cpp):
//   BM % TM == 0, BN % TN == 0, threads = (BM/TM)*(BN/TN) <= 1024, BK % 4 == 0,
//   tile loads divide evenly across threads, shared bytes <= 32768, TM*TN <= 64.
#include "fermi_common.hlsli"
#ifndef BM
#define BM 64
#endif
#ifndef BN
#define BN 64
#endif
#ifndef BK
#define BK 16
#endif
#ifndef TM
#define TM 4
#endif
#ifndef TN
#define TN 4
#endif
#ifndef VEC
#define VEC 0
#endif
#ifndef UNROLL
#define UNROLL 0
#endif
#ifndef DBUF
#define DBUF 0
#endif
#ifndef PAD
#define PAD 1
#endif

#define TX (BN / TN)
#define TY (BM / TM)
#define NT (TX * TY)
#if DBUF
#define NBUF 2
#else
#define NBUF 1
#endif
#if UNROLL
#define KLOOP [unroll]
#else
#define KLOOP [loop]
#endif

groupshared float sA[NBUF][BK][BM + PAD];
groupshared float sB[NBUF][BK][BN + PAD];

#if VEC
// Quad loads: A tile has BM*BK/4 quads (BK/4 per row), B tile BK*BN/4 quads (BN/4 per row).
#define LA (BM * BK / 4 / NT)
#define LB (BK * BN / 4 / NT)
typedef float4 RegT;
#else
#define LA (BM * BK / NT)
#define LB (BK * BN / NT)
typedef float RegT;
#endif

void fetch(uint row0, uint col0, uint k0, uint li, out RegT ra[LA], out RegT rb[LB])
{
#if VEC
    [unroll] for (uint i = 0; i < LA; ++i)
    {
        uint q = li + i * NT;
        ra[i] = bc_load_a4(row0 + q / (BK / 4), k0 + (q % (BK / 4)) * 4);
    }
    [unroll] for (uint j = 0; j < LB; ++j)
    {
        uint q = li + j * NT;
        rb[j] = bc_load_b4(k0 + q / (BN / 4), col0 + (q % (BN / 4)) * 4);
    }
#else
    [unroll] for (uint i = 0; i < LA; ++i)
    {
        uint e = li + i * NT;
        ra[i] = bc_load_a(row0 + e / BK, k0 + e % BK);
    }
    [unroll] for (uint j = 0; j < LB; ++j)
    {
        uint e = li + j * NT;
        rb[j] = bc_load_b(k0 + e / BN, col0 + e % BN);
    }
#endif
}

void commit(uint buf, uint li, RegT ra[LA], RegT rb[LB])
{
#if VEC
    [unroll] for (uint i = 0; i < LA; ++i)
    {
        uint q = li + i * NT;
        uint m = q / (BK / 4), k = (q % (BK / 4)) * 4;
        sA[buf][k][m] = ra[i].x;
        sA[buf][k + 1][m] = ra[i].y;
        sA[buf][k + 2][m] = ra[i].z;
        sA[buf][k + 3][m] = ra[i].w;
    }
    [unroll] for (uint j = 0; j < LB; ++j)
    {
        uint q = li + j * NT;
        uint k = q / (BN / 4), n = (q % (BN / 4)) * 4;
        sB[buf][k][n] = rb[j].x;
        sB[buf][k][n + 1] = rb[j].y;
        sB[buf][k][n + 2] = rb[j].z;
        sB[buf][k][n + 3] = rb[j].w;
    }
#else
    [unroll] for (uint i = 0; i < LA; ++i)
    {
        uint e = li + i * NT;
        sA[buf][e % BK][e / BK] = ra[i];
    }
    [unroll] for (uint j = 0; j < LB; ++j)
    {
        uint e = li + j * NT;
        sB[buf][e / BN][e % BN] = rb[j];
    }
#endif
}

[numthreads(TX, TY, 1)]
void main(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID, uint li : SV_GroupIndex)
{
    uint row0 = gRowBase + gid.y * BM;
    uint col0 = gid.x * BN;
    float acc[TM * TN];
    [unroll] for (uint z = 0; z < TM * TN; ++z)
        acc[z] = 0.0f;
    RegT ra[LA];
    RegT rb[LB];
    uint tiles = (gK + BK - 1) / BK;

    fetch(row0, col0, 0, li, ra, rb);
    commit(0, li, ra, rb);
    GroupMemoryBarrierWithGroupSync();
    [loop] for (uint t = 0; t < tiles; ++t)
    {
#if DBUF
        uint cur = t & 1;
        if (t + 1 < tiles)
            fetch(row0, col0, (t + 1) * BK, li, ra, rb);
#else
        uint cur = 0;
#endif
        KLOOP for (uint k = 0; k < BK; ++k)
        {
            float a[TM];
            float b[TN];
            [unroll] for (uint i = 0; i < TM; ++i)
                a[i] = sA[cur][k][lid.y + i * TY];
            [unroll] for (uint j = 0; j < TN; ++j)
                b[j] = sB[cur][k][lid.x + j * TX];
            [unroll] for (uint i2 = 0; i2 < TM; ++i2)
                [unroll] for (uint j2 = 0; j2 < TN; ++j2)
                    acc[i2 * TN + j2] = mad(a[i2], b[j2], acc[i2 * TN + j2]);
        }
#if DBUF
        if (t + 1 < tiles)
            commit(cur ^ 1, li, ra, rb);
        GroupMemoryBarrierWithGroupSync();
#else
        GroupMemoryBarrierWithGroupSync();
        if (t + 1 < tiles)
        {
            fetch(row0, col0, (t + 1) * BK, li, ra, rb);
            commit(0, li, ra, rb);
        }
        GroupMemoryBarrierWithGroupSync();
#endif
    }
    [unroll] for (uint i3 = 0; i3 < TM; ++i3)
        [unroll] for (uint j3 = 0; j3 < TN; ++j3)
            bc_store_c(row0 + lid.y + i3 * TY, col0 + lid.x + j3 * TX, acc[i3 * TN + j3]);
}
