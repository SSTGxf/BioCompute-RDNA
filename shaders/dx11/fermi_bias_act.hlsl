// Unfused epilogue pass: C = act(C + bias), in place, one row per group row.
// Used only to measure what fusing the epilogue into the GEMM (F8) saves; same arithmetic as
// bc_epilogue. Dispatch (ceil(N/256), rows, 1) with gRowBase as the first row.
#include "fermi_common.hlsli"

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint li : SV_GroupIndex)
{
    uint r = gRowBase + gid.y;
    uint c = gid.x * 256 + li;
    if (r >= gM || c >= gN)
        return;
    gC.Store((r * gN + c) << 2, asuint(bc_epilogue(asfloat(gC.Load((r * gN + c) << 2)), c)));
}
