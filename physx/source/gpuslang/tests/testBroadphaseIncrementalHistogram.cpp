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

// P5 Step 4 (BDA, engine launch path): verification of
// broadphaseIncrementalHistogram.slang (computeIncrementalComparisonHistograms
// _Stage1/_Stage2) driven through PxgCudaShim EXACTLY as the engine launches
// them — a REAL PxgBroadPhaseDesc filled with live device addresses, ONE bpDesc
// pointer packed into the {8}-byte push blob, and the engine grid (32 x 256).
// Every output is compared bit-exactly against a C++ transcription of the CUDA
// kernels (5.13, two-level prefix sums):
//   incrementalComparisons       PxU32 per projection, exclusive within its warp
//   incrementalWarpComparisons   PxU64 per 32 projections; block-relative after
//                                stage 1, device-wide after stage 2
//   incrementalBlockComparisons  PxU64 per block
//   totalIncrementalComparisons  PxU64[3], inline in the desc
// Guard elements behind each output catch a write past the engine's allocation.
//
// Cases: a small one whose sums fit 32 bits, one with a partial last warp and
// idle blocks, one whose warp bases, block totals and grand totals each exceed
// 2^32, and a large teleport with unit histogram steps, whose grand total exceeds
// 2^32 and whose stage 2 needs a second pass over the block's warps.

#include "pxgTestFramework.h"
#include "PxgCudaShim.h"

#include "PxgBroadPhaseDesc.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <random>
#include <vector>

namespace
{
using namespace pxgtest;

static std::vector<uint8_t> bpShimLoader(const char* file) { return loadShaderBlob(file); }

struct BpDescRig
{
    physx::gpuslang::PxgCudaShim* shim;
    physx::PxgBroadPhaseDesc desc;
    explicit BpDescRig(physx::gpuslang::PxgCudaShim* s) : shim(s) { std::memset(&desc, 0, sizeof(desc)); }
    physx::gpuslang::PxgDevicePtr alloc(const void* data, size_t bytes)
    {
        physx::gpuslang::PxgDevicePtr p = 0;
        shim->memAlloc(&p, bytes);
        if (p && data) shim->memcpyHtoD(p, data, bytes);
        return p;
    }
    physx::gpuslang::PxgDevicePtr upload() { return alloc(&desc, sizeof(desc)); }
};

// histStep: a histogram grows by [0, histStep) per projection; the engine's own
// histograms use 2 (each projection is one start or end point, or none).
struct IncHistCase
{
    uint32_t seed;
    uint32_t numHandles;
    uint32_t histStep;
    bool expectBlockOver32;  // some block total and block-relative warp base >= 2^32
    bool expectTotalOver32;  // every grand total >= 2^32
};

void runIncrementalHistogram(const IncHistCase& tc)
{
    using namespace physx;
    using physx::gpuslang::PxgCudaShim;
    using physx::gpuslang::PxgKernelDef;
    using physx::gpuslang::PxgDevicePtr;
    using physx::gpuslang::PxgResult;

    std::mt19937 rng(tc.seed);

    const uint32_t numHandles = tc.numHandles;
    const uint32_t nbProj = numHandles * 2;
    const uint32_t NUM_BLOCKS = 32;
    const uint32_t BLOCK = 256;
    const uint32_t WARP = 32;
    const uint32_t nbWarps = (nbProj + WARP - 1) / WARP; // the engine's allocation (PxgCudaBroadPhaseSap.cpp)
    const uint32_t GUARD = 8;

    // ---- inputs (per axis / per (frame,axis)) ----
    std::vector<uint32_t> ranks[3], handles[3];
    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        ranks[axis].resize(nbProj);
        handles[axis].resize(nbProj);
        for (uint32_t i = 0; i < nbProj; ++i)
        {
            uint32_t rank = (rng() % 100 < 15) ? (nbProj + (rng() % 2000)) : (rng() % nbProj);
            ranks[axis][i] = rank;
            const uint32_t isStart = rng() & 1u;
            const uint32_t isNew = rng() & 1u;
            const uint32_t isDeleted = (rng() % 100 < 10) ? 1u : 0u;
            const uint32_t handle = rng() % 100000u;
            handles[axis][i] = (handle << 3) | isStart | (isNew << 1) | (isDeleted << 2);
        }
    }

    // startPtHistogram[frame][axis] / endPtHistogram[frame][axis]: prefix sums
    std::vector<uint32_t> startHist[2][3], endHist[2][3];
    for (uint32_t frame = 0; frame < 2; ++frame)
        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            startHist[frame][axis].resize(nbProj);
            endHist[frame][axis].resize(nbProj);
            uint32_t accS = 0, accE = 0;
            for (uint32_t i = 0; i < nbProj; ++i)
            {
                startHist[frame][axis][i] = accS;
                endHist[frame][axis][i] = accE;
                accS += rng() % tc.histStep;
                accE += rng() % tc.histStep;
            }
        }

    // ---- reference ----
    const uint32_t nbBlocksRequired = (nbProj + BLOCK - 1) / BLOCK;
    const uint32_t numIterationPerBlock = (nbBlocksRequired + NUM_BLOCKS - 1) / NUM_BLOCKS;

    std::vector<uint32_t> refInc[3];
    std::vector<uint64_t> refWarp1[3], refWarp2[3], refBlock[3]; // warp bases after stage 1 / stage 2
    uint64_t refTotal[3] = { 0, 0, 0 };
    uint64_t maxWarpSum = 0, maxBlock = 0, maxWarpRel = 0, minTotal = ~0ull;
    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        refInc[axis].assign(nbProj, 0);
        refWarp1[axis].assign(nbWarps, 0);
        refWarp2[axis].assign(nbWarps, 0);
        refBlock[axis].assign(NUM_BLOCKS, 0);
        std::vector<uint32_t> comp(nbProj, 0);
        for (uint32_t i = 0; i < nbProj; ++i)
        {
            const uint32_t rank = ranks[axis][i];
            const uint32_t sh = handles[axis][i];
            const bool isDownPass = i <= rank;
            const bool isStartHandle = (sh & 1u) != 0u;
            const bool isDeleted = (sh & (1u << 2)) != 0u;
            const uint32_t start = isDownPass ? i : (rank + 1);
            const uint32_t end = isDownPass ? std::min(rank, nbProj - 1) : i;
            uint32_t c = 0;
            if (!isDeleted)
            {
                const uint32_t frame = isDownPass ? 1u : 0u;
                const std::vector<uint32_t>& H = isStartHandle ? endHist[frame][axis] : startHist[frame][axis];
                c = H[end] - H[start];
            }
            comp[i] = c;
        }
        // stage 1: 32-bit exclusive prefix within the warp, 64-bit warp base within the block
        const uint32_t projPerBlock = numIterationPerBlock * BLOCK;
        for (uint32_t b = 0; b < NUM_BLOCKS; ++b)
        {
            uint64_t blockAcc = 0;
            for (uint32_t s = b * projPerBlock; s < std::min((b + 1) * projPerBlock, nbProj); s += WARP)
            {
                refWarp1[axis][s / WARP] = blockAcc;
                maxWarpRel = std::max(maxWarpRel, blockAcc);
                uint64_t warpAcc = 0;
                for (uint32_t i = s; i < std::min(s + WARP, nbProj); ++i)
                {
                    refInc[axis][i] = uint32_t(warpAcc);
                    warpAcc += comp[i];
                }
                maxWarpSum = std::max(maxWarpSum, warpAcc);
                blockAcc += warpAcc;
            }
            refBlock[axis][b] = blockAcc;
            maxBlock = std::max(maxBlock, blockAcc);
        }
        // stage 2: the exclusive prefix over the block totals goes to the warp bases only
        uint64_t acc = 0;
        for (uint32_t b = 0; b < NUM_BLOCKS; ++b)
        {
            const uint32_t warpsPerBlock = projPerBlock / WARP;
            for (uint32_t w = b * warpsPerBlock; w < std::min((b + 1) * warpsPerBlock, nbWarps); ++w)
                refWarp2[axis][w] = refWarp1[axis][w] + acc;
            acc += refBlock[axis][b];
        }
        refTotal[axis] = acc;
        minTotal = std::min(minTotal, acc);
    }
    // the case must exercise what it claims, and respect the .cu's "a warp's sum fits in 32 bits"
    PXG_CHECK_MSG(maxWarpSum <= 0xffffffffull, "case setup: warp sum %llu", (unsigned long long)maxWarpSum);
    if (tc.expectBlockOver32)
        PXG_CHECK_MSG(maxBlock > 0xffffffffull && maxWarpRel > 0xffffffffull, "case setup: block %llu warp base %llu",
                      (unsigned long long)maxBlock, (unsigned long long)maxWarpRel);
    if (tc.expectTotalOver32)
        PXG_CHECK_MSG(minTotal > 0xffffffffull, "case setup: total %llu", (unsigned long long)minTotal);

    // ---- device ----
    PxgSlangComputeDevice* dev = testDevice();
    const PxgKernelDef manifest[] = {
        { "broadphaseIncrementalHistogram.spv", "computeIncrementalComparisonHistograms_Stage1", 8u, 0 },
        { "broadphaseIncrementalHistogram.spv", "computeIncrementalComparisonHistograms_Stage2", 8u, 0 },
    };
    PxgCudaShim shim(dev, manifest, 2, &bpShimLoader);

    const uint64_t FILL64 = 0xdeadbeefdeadbeefull;
    std::vector<uint32_t> incInit(nbProj + GUARD, 0xdeadbeefu);
    std::vector<uint64_t> warpInit(nbWarps + GUARD, FILL64);
    std::vector<uint64_t> blockInit(NUM_BLOCKS + GUARD, FILL64);

    BpDescRig rig(&shim);
    PxgDevicePtr dRanks[3], dHand[3], dInc[3], dWarp[3], dBlock[3], dSH[2][3], dEH[2][3];
    for (uint32_t ax = 0; ax < 3; ++ax)
    {
        dRanks[ax] = rig.alloc(ranks[ax].data(), nbProj * 4);
        dHand[ax] = rig.alloc(handles[ax].data(), nbProj * 4);
        dInc[ax] = rig.alloc(incInit.data(), incInit.size() * 4);
        dWarp[ax] = rig.alloc(warpInit.data(), warpInit.size() * 8);
        dBlock[ax] = rig.alloc(blockInit.data(), blockInit.size() * 8);
        for (uint32_t fr = 0; fr < 2; ++fr)
        {
            dSH[fr][ax] = rig.alloc(startHist[fr][ax].data(), nbProj * 4);
            dEH[fr][ax] = rig.alloc(endHist[fr][ax].data(), nbProj * 4);
        }
    }
    if (!dRanks[0]) { std::printf("  NOTE: no BDA -> skip\n"); return; }

    rig.desc.numPreviousHandles = numHandles;
    for (uint32_t ax = 0; ax < 3; ++ax)
    {
        rig.desc.boxProjectionRanks[ax] = reinterpret_cast<PxU32*>(dRanks[ax]);
        rig.desc.boxHandles[0][ax] = reinterpret_cast<PxU32*>(dHand[ax]);
        rig.desc.incrementalComparisons[ax] = reinterpret_cast<PxU32*>(dInc[ax]);
        rig.desc.incrementalWarpComparisons[ax] = reinterpret_cast<PxU64*>(dWarp[ax]);
        rig.desc.incrementalBlockComparisons[ax] = reinterpret_cast<PxU64*>(dBlock[ax]);
        rig.desc.totalIncrementalComparisons[ax] = FILL64;
        for (uint32_t fr = 0; fr < 2; ++fr)
        {
            rig.desc.startPtHistogram[fr][ax] = reinterpret_cast<PxU32*>(dSH[fr][ax]);
            rig.desc.endPtHistogram[fr][ax] = reinterpret_cast<PxU32*>(dEH[fr][ax]);
        }
    }
    const PxgDevicePtr dDesc = rig.upload();

    struct { uint64_t bpDesc; } prm = { dDesc };

    // compare every output against the reference; the guards must keep the fill
    auto checkOutputs = [&](const char* stage, const std::vector<uint64_t>* refWarp) {
        for (uint32_t ax = 0; ax < 3; ++ax)
        {
            std::vector<uint32_t> gInc(incInit.size());
            std::vector<uint64_t> gWarp(warpInit.size()), gBlock(blockInit.size());
            shim.memcpyDtoH(gInc.data(), dInc[ax], gInc.size() * 4);
            shim.memcpyDtoH(gWarp.data(), dWarp[ax], gWarp.size() * 8);
            shim.memcpyDtoH(gBlock.data(), dBlock[ax], gBlock.size() * 8);
            size_t misI = 0, misW = 0, misB = 0, firstI = 0, firstW = 0, firstB = 0;
            for (size_t i = 0; i < gInc.size(); ++i)
                if (gInc[i] != (i < nbProj ? refInc[ax][i] : 0xdeadbeefu) && misI++ == 0) firstI = i;
            for (size_t i = 0; i < gWarp.size(); ++i)
                if (gWarp[i] != (i < nbWarps ? refWarp[ax][i] : FILL64) && misW++ == 0) firstW = i;
            for (size_t i = 0; i < gBlock.size(); ++i)
                if (gBlock[i] != (i < NUM_BLOCKS ? refBlock[ax][i] : FILL64) && misB++ == 0) firstB = i;
            PXG_CHECK_MSG(misI == 0, "%s axis %u: %zu within-warp offset mismatches (first at %zu of %u: gpu=%u)", stage,
                          ax, misI, firstI, nbProj, gInc[firstI]);
            PXG_CHECK_MSG(misW == 0, "%s axis %u: %zu warp base mismatches (first at %zu of %u: gpu=%llu)", stage, ax,
                          misW, firstW, nbWarps, (unsigned long long)gWarp[firstW]);
            PXG_CHECK_MSG(misB == 0, "%s axis %u: %zu block total mismatches (first at %zu: gpu=%llu)", stage, ax, misB,
                          firstB, (unsigned long long)gBlock[firstB]);
        }
    };

    PXG_CHECK_MSG(shim.launchKernel(0, 32, 1, 1, &prm, sizeof(prm)) == PxgResult::Success, "launch stage1");
    shim.streamSynchronize();
    checkOutputs("stage1", refWarp1);
    PXG_CHECK_MSG(shim.launchKernel(1, 32, 1, 1, &prm, sizeof(prm)) == PxgResult::Success, "launch stage2");
    shim.streamSynchronize();
    checkOutputs("stage2", refWarp2); // the offsets and block totals stay as stage 1 wrote them

    // the whole desc comes back: only the inline grand totals may have changed
    PxgBroadPhaseDesc gDesc;
    shim.memcpyDtoH(&gDesc, dDesc, sizeof(gDesc));
    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        PXG_CHECK_MSG(gDesc.totalIncrementalComparisons[axis] == refTotal[axis], "axis %u total: gpu=%llu ref=%llu", axis,
                      (unsigned long long)gDesc.totalIncrementalComparisons[axis], (unsigned long long)refTotal[axis]);
        rig.desc.totalIncrementalComparisons[axis] = gDesc.totalIncrementalComparisons[axis];
    }
    PXG_CHECK_MSG(std::memcmp(&gDesc, &rig.desc, sizeof(gDesc)) == 0, "a desc field besides the totals changed");

    for (uint32_t ax = 0; ax < 3; ++ax)
    {
        for (PxgDevicePtr p : { dRanks[ax], dHand[ax], dInc[ax], dWarp[ax], dBlock[ax] }) shim.memFree(p);
        for (uint32_t fr = 0; fr < 2; ++fr) { shim.memFree(dSH[fr][ax]); shim.memFree(dEH[fr][ax]); }
    }
    shim.memFree(dDesc);
}

PXG_TEST(broadphaseIncrementalHistogram_stage1and2)
{
    runIncrementalHistogram({ 14000, 6000, 2, false, false }); // 375 full warps, 2 tiles per block
}

// 4106 projections = 128 warps + 10: the last warp is partial, blocks 17..31 are idle
PXG_TEST(broadphaseIncrementalHistogram_partialWarp)
{
    runIncrementalHistogram({ 14001, 2053, 2, false, false });
}

// Steps below 8000 bound a warp's sum by 32 * 12000 * 8000 < 2^32, while a block of
// 16 warps and the grand total exceed 2^32 (5.12's 32-bit sums wrapped here).
PXG_TEST(broadphaseIncrementalHistogram_over32Bits)
{
    runIncrementalHistogram({ 14002, 6000, 8000, true, true });
}

// Random ranks over 280000 projections with the engine's unit steps: the grand total
// alone exceeds 2^32, as after a large teleport.  35 tiles per block are 280 warps,
// so stage 2's `i += blockDim.x` loop runs a second time.
PXG_TEST(broadphaseIncrementalHistogram_largeTeleport)
{
    runIncrementalHistogram({ 14003, 140000, 2, false, true });
}

} // namespace
