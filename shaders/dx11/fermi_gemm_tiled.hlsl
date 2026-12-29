// F1-F3: shared-memory tiled GEMM, one output per thread.
//   TILE_M x TILE_N outputs per group, numthreads(TILE_N, TILE_M), K staged in TILE_K slices.
//   F1: 8x8 (TILE_K 8), F2: 16x16 (TILE_K 16), F3: 32x8 rectangular (32 columns so a full
//   Fermi warp reads one contiguous 128-byte row segment of B and writes one of C).
// A is padded by one word per row in shared memory to avoid 32-bank conflicts on GF110.
#include "fermi_common.hlsli"
#ifndef TILE_M
#define TILE_M 16
#endif
#ifndef TILE_N
#define TILE_N 16
#endif
#ifndef TILE_K
#define TILE_K 16
#endif
#define NT (TILE_M * TILE_N)
#define LOADS_A ((TILE_M * TILE_K + NT - 1) / NT)
#define LOADS_B ((TILE_K * TILE_N + NT - 1) / NT)

groupshared float sA[TILE_M][TILE_K + 1];
groupshared float sB[TILE_K][TILE_N];

[numthreads(TILE_N, TILE_M, 1)]
void main(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID, uint li : SV_GroupIndex)
{
    uint row0 = gRowBase + gid.y * TILE_M;
    uint col0 = gid.x * TILE_N;
    float acc = 0.0f;
    [loop] for (uint k0 = 0; k0 < gK; k0 += TILE_K)
    {
        [unroll] for (uint i = 0; i < LOADS_A; ++i)
        {
            uint e = li + i * NT;
            if (e < TILE_M * TILE_K)
                sA[e / TILE_K][e % TILE_K] = bc_load_a(row0 + e / TILE_K, k0 + e % TILE_K);
        }
        [unroll] for (uint j = 0; j < LOADS_B; ++j)
        {
            uint f = li + j * NT;
            if (f < TILE_K * TILE_N)
                sB[f / TILE_N][f % TILE_N] = bc_load_b(k0 + f / TILE_N, col0 + f % TILE_N);
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint k = 0; k < TILE_K; ++k)
            acc = mad(sA[lid.y][k], sB[k][lid.x], acc);
        GroupMemoryBarrierWithGroupSync();
    }
    bc_store_c(row0 + lid.y, col0 + lid.x, acc);
}
