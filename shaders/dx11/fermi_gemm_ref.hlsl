// F0: reference GEMM. One thread per output, operands read straight from global memory.
// Correctness baseline for every optimized kernel; deliberately not tuned.
#include "fermi_common.hlsli"

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint r = gRowBase + gid.y * 16 + lid.y;
    uint c = gid.x * 16 + lid.x;
    if (r >= gM || c >= gN)
        return;
    float acc = 0.0f;
    [loop] for (uint k = 0; k < gK; ++k)
        acc = mad(asfloat(gA.Load((r * gK + k) << 2)), asfloat(gB.Load((k * gN + c) << 2)), acc);
    bc_store_c(r, c, acc);
}
