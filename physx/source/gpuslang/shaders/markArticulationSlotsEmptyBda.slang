// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2025 NVIDIA Corporation. All rights reserved.

// markArticulationSlotsEmptyBda.slang
//
// markArticulationSlotsEmptyLaunch (gpusimulationcontroller/src/CUDA/
// updateBodiesAndShapes.cu, new in 5.13) on the ENGINE launch ABI.
//
// The kinematic update without an index list (npArtiUpdateKin.slang) walks every slot
// and skips one whose data.index is not the slot.  This kernel writes that marker,
// 0xFFFFFFFF, into the records of the articulations removed since the last step.
//
// Launched from PxgSimulationCore::markRemovedArticulationSlotsEmpty: one thread per slot,
// grid ceil(nbSlots / 256), never with nbSlots == 0, no grid-stride loop.  `slots` is a
// pinned host array that reaches the blob already translated (getMappedDeviceConstPtr).
//
// Port-only: dispatches are deferred to the next flush, so a host write to that array
// between the launch and the flush would be seen by the kernel.

import pxgSlangArticulationDesc;

struct MarkSlotsEmptyParams
{
    uint64_t articulations; // @0  PxgArticulation*
    uint64_t slots;         // @8  const PxU32*
    uint nbSlots;           // @16 (+4 pad -> 24)
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<MarkSlotsEmptyParams> gMarkSlots;

[shader("compute")]
[numthreads(256, 1, 1)]   // PxgSimulationCoreKernelBlockDim::NEW_ARTICULATION
void markArticulationSlotsEmptyLaunch(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint i = dispatchThreadId.x;
    const uint nbSlots = gMarkSlots.nbSlots;
    if (i < nbSlots)
    {
        // the clamp bounds the load a masked-off SIMD lane speculates (P9.22)
        const uint slot = (Ptr<uint>(gMarkSlots.slots))[min(i, nbSlots - 1u)];
        (Ptr<uint>(gMarkSlots.articulations + uint64_t(slot) * PXG_ARTI_STRIDE
                   + PXG_ARTI_DATA_INDEX))[0] = 0xFFFFFFFFu;
    }
}
