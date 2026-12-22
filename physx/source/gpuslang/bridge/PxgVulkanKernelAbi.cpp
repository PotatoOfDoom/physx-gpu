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

// See PxgVulkanKernelAbi.h.  One row per kernel brought up on the engine
// launch path (P5 Step 4); argument sizes are transcribed from the CUDA
// __global__ signature verbatim -- EXCEPT the eight sized-only rows that
// deliberately follow the HOST pack instead (propagateStaticSolverBodyVelocitiesTGS,
// ps_solveRigidAttachmentsLaunch, ps_updateUserBufferLaunch,
// removeContactManagers_Stage1..4, sb_copyOrApplySoftBodyDataDEPRECATED; each named
// with its reason in tools/check_launch_abi_pack.py's KNOWN_ROW_FOLLOWS_HOST).
// Pointer = 8, PxU32/float/enum = 4, PxU16 = 2, PxU8/bool = 1; aggregates passed
// BY VALUE get their sizeof (PhysX passes large aggregates by device pointer, so
// by-value structs stay small).
//
// P9.97b: check_launch_abi_pack.py holds every row PER ARGUMENT against its CUDA
// signature and against every launch site's host pack (both launch forms), and
// models array[:argCount] and hostPtrMask as the bridge does; check_push_block.py
// holds every shader's push block to the row's layout AS THE BRIDGE PLACES IT
// (paramAlign: an 80-byte writer goes to a 16-byte boundary).

#include "PxgVulkanKernelAbi.h"

#include <cstring>

namespace physx
{
namespace gpuslang
{
namespace
{

// gpucommon/src/CUDA/MemCopyBalanced.cu:
//   MemCopyBalanced(CopyDesc* descs, PxU32 count)
static const uint8_t kMemCopyBalanced[] = { 8, 4 };

// gpubroadphase/src/CUDA/broadphase.cu:
//   translateAABBsLaunch(const PxBounds3* in, PxgIntegerAABB* out,
//                        const PxReal* contactDistances, const PxU32* envIds,
//                        PxU32 boxesCapacity, PxU8 x6 shift/envID bits)
static const uint8_t kTranslateAABBs[] = { 8, 8, 8, 8, 4, 1, 1, 1, 1, 1, 1 };

// broadphase.cu: clearNewFlagLaunch(const PxgBroadPhaseDesc*) / bpSignalComplete(PxU32*)
static const uint8_t kOnePtr[] = { 8 };

// broadphase.cu: initializeSapBox1DLaunch(const PxgBroadPhaseDesc*, PxU32 numHandles, bool isNew)
static const uint8_t kSapBoxInit[] = { 8, 4, 1 };

// radixSortImpl.cu: (PxgRadixSortDesc* desc, PxU32 numKeys, PxU32 startBit)
static const uint8_t kRadixDesc[] = { 8, 4, 4 };

// broadphase.cu: (const PxgBroadPhaseDesc* bpDesc, bool isIncremental)
static const uint8_t kBpDescBool[] = { 8, 1 };

// forwardDynamic2.cu:1056 computeUnconstrainedVelocities1TLaunch(
//   const PxgArticulationCoreDesc*, const bool directAPI,
//   const bool recomputeBlockFormat)
// -> pointer @0, bools @8 and @9 -> 10, rounded to the 8-alignment = 16-byte
// blob.  Shaped like kBpDescBool with a second one-byte argument: the first row
// in this table with TWO adjacent bools, which is why the shader reads both out
// of one word rather than declaring two fields.  (P8.83)
static const uint8_t kArtiDescTwoBool[] = { 8, 1, 1 };

// internalConstraints2.cu:1200 setupInternalConstraintLaunch1T(
//   PxgArticulationCoreDesc*, PxReal stepDt, PxReal dt, PxReal invDt,
//   bool isTGSSolver)
// -> pointer @0, floats @8/@12/@16, bool as ONE byte @20 = 21-byte blob (the
// shader reads the word at 20 and masks 0xFF, the updateBodiesLaunch_Part2
// arrangement).  (P8.97d)
static const uint8_t kArtiSetupInternal[] = { 8, 4, 4, 4, 1 };

// internalConstraints2.cu:2777 artiSolveInternalTendonAndMimicJointConstraints1T(
//   const PxgArticulationCoreDesc*, PxReal biasCoefficient, PxReal dt,
//   PxReal recipDt, bool velocityIteration, bool isTGS)
// -> pointer @0, floats @8/@12/@16, TWO adjacent bool bytes @20 and @21 =
// 22-byte blob (the shader reads one word at 20: velocityIteration in byte 0,
// isTGS in byte 1 -- the P8.83 two-bool arrangement).  (P8.98c)
static const uint8_t kArtiSolveTM[] = { 8, 4, 4, 4, 1, 1 };

// internalConstraints2.cu:3847 artiPropagateRigidImpulsesAndSolveSelfConstraintsTGS1T(
//     PxgArticulationCoreDesc*, const PxgSolverCoreDesc*, const bool velocityIteration,
//     const PxReal elapsedTime, const PxgSolverSharedDesc<IterativeSolveDataTGS>*,
//     bool doFriction, const PxReal rigidContactBiasCoefficient)
// 5.12 appended rigidContactBiasCoefficient: bool @32, float @36 -> 40-byte
// blob (5.6.1: {8,8,1,4,8,1}, 33 -> 40).  The PGS twin reads it as the
// static-contact friction velMultiplier numerator; the TGS twin ignores it.
static const uint8_t kArtiSolveSelf[] = { 8, 8, 1, 4, 8, 1, 4 };

// internalConstraints2.cu:2633 artiSolveInternalConstraintsTGS1T(
//     PxgArticulationCoreDesc*, PxReal dt, PxReal invDt, bool velocityIteration,
//     PxReal elapsedTime, PxReal articulationBiasCoefficient,
//     PxReal rigidContactBiasCoefficient, const PxU32* staticContactUniqueIds,
//     const PxU32* staticJointUniqueIds, const PxgSolverSharedDesc<IterativeSolveDataTGS>*,
//     bool doFriction, bool isExternalForceEveryStep,
//     bool doFrictionDrivePosLimit, Dy::...::VelLimit::Enum doVelLimit,
//     bool doStaticContactsAnd1dConstraints)
// -> pointer @0, floats @8/@12, bool @16, floats @20/@24/@28, three pointers
// @32/@40/@48, THREE adjacent bool bytes @56..@58 (one word read in the
// shader), enum word @60, bool @64 = 65 -> 72-byte blob.  5.12 split the bias
// coefficient in two (the new float fills 5.6.1's tail pad @28) and dropped
// residualReportingEnabled (5.6.1 bytes @56..@59 were doFriction, residual,
// extEvery, doFDPL).  The two UID pointers and doFriction are dead on the TGS
// path but stay in the row.  (P8.100d)
static const uint8_t kArtiSolveInternalTGS[] = { 8, 4, 4, 1, 4, 4, 4, 8, 8, 8, 1, 1, 1, 4, 1 };

// forwardDynamic2.cu:3643 artiPropagateImpulses2TGS(PxgArticulationCoreDesc*,
//     const PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveDataTGS>*,
//     PxU32 partitionId)
// -> three pointers @0/@8/@16 + PxU32 @24 = 28 -> 32-byte blob.  (P8.101b)
static const uint8_t kArtiPropImp2[] = { 8, 8, 8, 4 };

// forwardDynamic2.cu:3759 artiPropagateVelocityTGS(PxgArticulationCoreDesc*,
//     PxU32 partitionId, float4* velocityOutput)
// -> pointer @0, PxU32 @8 (4-byte tail-pad), pointer @16 = 24-byte blob.
// The GRID IS 2D: gridDim.y = nbSlabs (blockIdx.y is the slab id).  (P8.101c)
static const uint8_t kArtiPropVel[] = { 8, 4, 8 };

// gpusolver/src/CUDA/preIntegration.cu:
//   initStaticKinematics(PxU32 nbStaticKinematics, PxU32 nbSolverBodies,
//                        PxgSolverBodyData*, PxgSolverTxIData*, PxAlignedTransform*,
//                        float4* outVelocityPool, PxU32* activeNodeIndices, PxU32* solverBodyIndices)
static const uint8_t kInitStaticKin[] = { 4, 4, 8, 8, 8, 8, 8, 8 };

// gpusolver TGS kernels taking (PxgSolverCoreDesc*, PxgSolverSharedDesc<...>*)
static const uint8_t kTwoPtr[] = { 8, 8 };

// solverMultiBlockTGS.cu:1608 applyTGSSubstepGravity(const PxgSolverCoreDesc*,
//   const PxgSolverSharedDesc<IterativeSolveDataTGS>*, PxVec3 gravity) -- PxVec3 BY VALUE = 12.
// Host pack PxgTGSCudaSolverCore.cpp:1362-1367 {mSolverCoreDescd, mSharedDescd, gravity}:
// ptr @0, ptr @8, 12 bytes @16 -> 28, rounded to the 8-byte max alignment = 32.  (P9.95)
static const uint8_t kTwoPtrVec3[] = { 8, 8, 12 };

static const uint8_t kTwoPtrBool[] = { 8, 8, 1 };
// computeArtiCOM(PxU32 nbIndices, PxVec3* data, PxArticulationGPUIndex* gpuIndices,
//   bool rootFrame, const PxgArticulation* articulations) -- P8.112; 5.12 added
//   the leading nbIndices (the job guard): u32 @0, ptrs @8/@16, bool @24,
//   ptr @32 -> 40 (5.6.1: {8,8,1,8}).
static const uint8_t kArtiCom[] = { 4, 8, 8, 1, 8 };
// computeArtiDenseJacobians(float*, PxArticulationGPUIndex*, PxU32 nbIndices,
//   PxU32 maxLinks, PxU32 maxDofs, const PxgArticulation*) -- P8.113a
static const uint8_t kDenseJac[] = { 8, 8, 4, 4, 4, 8 };
// computeArtiCentroidalMomentumMatrices(float*, PxArticulationGPUIndex*,
//   PxU32 nbIndices, PxU32 maxDofs, const PxgArticulation*) -- P8.113b
static const uint8_t kCentroidal[] = { 8, 8, 4, 4, 8 };
// computeArtiGravityForces(PxU32 nbIndices, float* data, PxArticulationGPUIndex*,
//   PxU32 maxDofs, const PxgArticulation*, PxVec3 gravity) -- P8.114; 5.12 dropped
//   the rootMotion bool (it sat in the pad before the pointer, so nothing moves)
static const uint8_t kGravityForces[] = { 4, 8, 8, 4, 8, 12 };
// computeArtiCentrifugalForces(PxU32 nbIndices, float* data,
//   PxArticulationGPUIndex*, PxU32 maxDofs, const PxgArticulation*) -- P8.115;
//   5.12 dropped the rootMotion bool (same pad, nothing moves)
static const uint8_t kCentrifugal[] = { 4, 8, 8, 4, 8 };
// P8.117: artiUpdateKinematic -- six pointers, u32, pointer, pointer, u32, u32, bool.
//   5.13 replaced the PxgArticulationCoreDesc* @0 by the PxgArticulation* itself and
//   inserted nbSlots @76 before the bool.
static const uint8_t kUpdateKin[] = { 8, 8, 8, 8, 8, 8, 4, 8, 8, 4, 4, 1 };
// P8.118: the direct-API get/set family -- three pointers plus one to three u32
static const uint8_t kGetSet6[] = { 8, 8, 8, 4, 4, 4 };
static const uint8_t kGetSet5[] = { 8, 8, 8, 4, 4 };

// solverTGS: propagateAverageSolverBodyVelocityTGS(desc, sharedDesc,
//   bool isVelocityIteration, bool isLastPosIteration) -> 18, rounded to a 24-byte
//   blob.  5.12 dropped the trailing (dead) PxReal biasCoefficient (5.6.1:
//   {8,8,1,1,4}, the float @20).
static const uint8_t kPropagateAvg[] = { 8, 8, 1, 1 };

// solverTGS: writeBackBodiesTGS(desc, sharedDesc, PxU32 islandIndex)
static const uint8_t kWriteBackTGS[] = { 8, 8, 4 };

// solverTGS: solveWholeIslandTGS(desc, sharedDesc, PxU32 islandIndex,
//   bool doFriction, PxReal elapsedTime, PxReal minPen)
static const uint8_t kSolveWholeIslandTGS[] = { 8, 8, 4, 1, 4, 4 };

// solverTGS: concludeBlocksTGS(desc, sharedDesc, PxU32 islandIndex) -> 24-byte blob
static const uint8_t kConcludeBlocksTGS[] = { 8, 8, 4 };

// solverTGS: solveStaticBlockTGS / propagateStaticSolverBodyVelocitiesTGS
//   (desc, sharedDesc, PxU32 islandIndex, PxU32 nbStaticSlabs,
//    PxU32 maxStaticPartitions, PxReal elapsedTime, PxReal minPen) -> 40-byte blob
static const uint8_t kSolveStaticBlockTGS[] = { 8, 8, 4, 4, 4, 4, 4 };

// solverTGS: solveBlockUnified(desc, sharedDesc, PxU32 islandIndex,
//   PxU32 partitionIndex, bool doFriction, PxReal elapsedTime, PxReal minPen,
//   PxgArticulationCoreDesc*) -> 48-byte blob (bool byte @24, arti ptr @40)
static const uint8_t kSolveBlockUnified[] = { 8, 8, 4, 4, 1, 4, 4, 8 };

// solverTGS: markActiveSlabTGS(desc, sharedDesc, PxU32 islandIndex,
//   PxU32 lastPartition, PxReal minPen, PxReal elapsedTime,
//   PxgArticulationCoreDesc*) -> 40-byte blob (arti ptr @32; note minPen
//   precedes elapsedTime, unlike solveBlockUnified)
static const uint8_t kMarkActiveSlabTGS[] = { 8, 8, 4, 4, 4, 4, 8 };

// gpusolver PGS kernels (solverMultiBlock.cu, P5 Step 5 BDA):
// solveBlockPartition(PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveData>*,
//   PxU32 islandIndex, PxU32 partitionIndex, bool doFriction) -> 32-byte blob
//   (bool byte @24, bytes 25..31 padding)
static const uint8_t kSolveBlockPartitionPGS[] = { 8, 8, 4, 4, 1 };

// artiSolveBlockPartition(PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveData>*,
//   PxU32 islandIndex, PxU32 partitionIndex, bool doFriction,
//   const PxgArticulationCoreDesc*) -> 40-byte blob (the bool byte at 24,
//   the trailing pointer realigned to 32)
static const uint8_t kArtiSolveBlockPartitionPGS[] = { 8, 8, 4, 4, 1, 8 };

// concludeBlocks / writebackBlocks / writeBackBodies
//   (desc, sharedDesc, PxU32 islandIndex) -> 24-byte blob
static const uint8_t kDescsIslandPGS[] = { 8, 8, 4 };

// P9.91: accumulateThresholdStream.cu's body-index radix sort (thresholdStreamBda.slang),
//   bodyInputAndRanksSingleBlockLaunch / bodyInputAndRanksBlocksLaunch
//   (const PxgSolverCoreDesc*, PxgRadixSortDesc*, const PxU32 gStartBit) -> 24-byte blob.
//   Launched from PxgCudaSolverCore::radixSort (:1688/:1692) and its TGS twin (:1794).
//   The rest of the file's kernels take (desc) -> kOnePtr, (desc, rsDesc) or
//   (desc, sharedDesc) -> kTwoPtr.
static const uint8_t kThresholdRadix[] = { 8, 8, 4 };

// P9.92: gpubroadphase/src/CUDA/aggregate.cu (aggregateBda.slang), launched through the
// void** form by PxgAABBManager:
//   updateDirtyAggregate(PxgAggregate*, PxU32, PxU32*, PxgAggregate*, PxU32, const PxU32*,
//     const PxU32*) -> 56-byte blob
//   clearDirtyAggregates(PxgAggregate*, PxU32, PxU32*, PxU32) -> 32-byte blob
//   markAddedAndDeletedAggregatedBounds(PxgBroadPhaseDesc*, PxgAggregateDesc*, PxU32*, PxU32,
//     PxU32*, PxU32) -> 48-byte blob
//   updateAggregateBounds(PxgAggregateDesc*, PxBounds3*, PxReal*) -> kAggThreePtr
//   the rest take (desc) -> kOnePtr or two descs / a desc and a bitmap -> kTwoPtr
static const uint8_t kAggUpdateDirty[] = { 8, 4, 8, 8, 4, 8, 8 };
static const uint8_t kAggClearDirty[] = { 8, 4, 8, 4 };
static const uint8_t kAggMarkAddedDeleted[] = { 8, 8, 8, 4, 8, 4 };
static const uint8_t kAggThreePtr[] = { 8, 8, 8 };

// computeAverageSolverBodyVelocity / propagateSolverBodyVelocity
//   (const PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveData>*)
//   -> kTwoPtr (16 bytes)

// markActiveSlabPGS(const PxgSolverCoreDesc*, const
//   PxgSolverSharedDesc<IterativeSolveData>*, PxU32 islandIndex,
//   PxU32 lastPartition, PxgArticulationCoreDesc*) -> 32-byte blob (arti ptr
//   @24; NOTE: unlike markActiveSlabTGS there is no minPen/elapsedTime)
static const uint8_t kMarkActiveSlabPGS[] = { 8, 8, 4, 4, 8 };

// integration.cu: integrateCoreParallelLaunchTGS(PxU32 offset, desc, sharedDesc,
//   PxU32* islandIds, PxU32* islandStaticTouchCounts, PxU32* numCountedInteractions).
//   The PGS twin integrateCoreParallelLaunch (integration.cu) has the IDENTICAL
//   6-arg pack (only the shared-desc instantiation differs), so it shares this
//   row's argSizes.
static const uint8_t kIntegrateTGS[] = { 4, 8, 8, 8, 8, 8 };

// preIntegration.cu: preIntegrationLaunch(PxU32 offset, PxU32 nbSolverBodies,
//   PxReal dt, PxVec3 gravity, PxgSolverBodyData*, PxgSolverBodySleepData*,
//   PxgSolverTxIData*, const PxgBodySim*, const PxNodeIndex*,
//   PxAlignedTransform*, float4* outVel, PxU32* solverBodyIndices).  Same as
//   the TGS twin (kPreIntegrateTGS below) WITHOUT the trailing bool.
//   PxVec3 by value = 12 bytes -> 88-byte blob.
static const uint8_t kPreIntegratePGS[] = { 4, 4, 4, 12, 8, 8, 8, 8, 8, 8, 8, 8 };

// solverMultiBlock.cu: solveStaticBlock(PxgSolverCoreDesc*,
//   const PxgSolverSharedDesc<IterativeSolveData>*, PxU32 islandIndex,
//   PxU32 nbStaticSlabs, PxU32 maxStaticPartitions, bool doFriction)
//   -> 32-byte blob (bool byte @28, bytes 29..31 padding).  NOTE: unlike the
//   TGS twin there is no elapsedTime/minPen.
static const uint8_t kSolveStaticBlockPGS[] = { 8, 8, 4, 4, 4, 1 };

// solverMultiBlock.cu: propagateStaticSolverBodyVelocities(const
//   PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveData>*,
//   PxU32 islandIndex, PxU32 nbStaticSlabs, PxU32 maxStaticPartitions)
//   -> 32-byte blob (28 rounded to the 8-alignment).  The engine's launch
//   site reuses solveStaticBlock's 6-entry param array; the stray doFriction
//   byte lands in this blob's tail padding, so both packs produce the same
//   32 bytes (see the .slang push struct).
static const uint8_t kPropagateStaticPGS[] = { 8, 8, 4, 4, 4 };

// solverMultiBlock.cu: dmaConstraintResidual(const PxgConstraintWriteback*,
//   PxReal* residuals, PxU32 count) — also the shape of
//   clearFrictionPatchCounts(PxU32* frictionPatchCount,
//   PxU32* edgeIndicesToClear, PxU32 nbToClear) in constraintBlockPrePrep.cu.
static const uint8_t kTwoPtrU32[] = { 8, 8, 4 };
static const uint8_t kFourPtrU32[] = { 8, 8, 8, 8, 4 };

// updateTransformAndBoundArray.cu mergeTransformCacheAndBoundArrayChanges(
//   PxBounds3* deviceBounds, PxsCachedTransform* deviceTransforms,
//   const PxBounds3* boundsArray, const PxsCachedTransform* transformsArray,
//   const PxU32 numTransforms, const PxgBoundTransformUpdate* changes,
//   const PxU32 numChanges, const PxgShapeSim* shapeSims, const PxgBodySim* bodySims,
//   const PxgArticulation* articulations, const PxgShape* shapes)
// packed by PxgSimulationController::mergeBoundsAndTransformsChanges -> four pointers
// @0..@24, PxU32 @32, pointer @40, PxU32 @48, four pointers @56..@80 = 88 bytes
// (5.12: {8,8,8,8,8,8,4} = 56).
// hostPtrMask 0, for CUDA parity: the three host arrays are pinned and arrive
// ALREADY translated by getMappedDevicePtr (-> memHostGetDevicePointer
// -> PxgCudaShim::hostGetDevicePointer).  A mask bit would translate the device
// address a second time; where that address is not a host pointer the lookup
// yields 0 and translateHostPtrs refuses the launch.  (On llvmpipe a pinned
// allocation's device address equals its CPU address, so a mask would be inert
// there -- no test in this tree can observe it either way.)
static const uint8_t kMergeTcBound[] = { 8, 8, 8, 8, 4, 8, 4, 8, 8, 8, 8 };

// updateTransformAndBoundArray.cu mergeChangedAABBMgrHandlesLaunch(
//   const PxU32* updated, PxU32 nbUpdated, const PxU32* groups, PxU32 nbGroups,
//   PxU32* changedAABBMgrHandles, PxU32 nbChangedAABBMgrHandleWords) -> 48 bytes
// (5.12: one PxgUpdateActorDataDesc*).
static const uint8_t kMergeAabbHandles[] = { 8, 4, 8, 4, 8, 4 };

// gpusimulationcontroller updateBodiesAndShapes.cu:
//   updateShapesLaunch(const PxgNewShapeSim*, PxgShapeSim*, PxU32 nbNewShapes)
static const uint8_t kUpdateShapes[] = { 8, 8, 4 };

// updateBodiesAndShapes.cu:559 updateArticulationsLaunch(
//     const PxgUpdateArticulationDesc*, const PxgArticulationSimUpdate*,
//     PxU32 nbSimUpdates, const PxReal* dofData, bool directAPI)
// -> 40-byte blob (the bool byte lands at 32 after dofData realigns to 24).
// hostPtrMask 0: the engine resolves simUpdates/dofData through
// getMappedDevicePtr before the launch (PxgSimulationCore.cpp:2431-2433).
static const uint8_t kUpdateArticulations[] = { 8, 8, 4, 8, 1 };

// gpunarrowphase cudaBox.cu: boxBoxNphase_Kernel(PxU32 numTests, 14 device
//   pointers, PxU32 patchBytesLimit, contactBytesLimit, forceBytesLimit,
//   PxReal toleranceLength) — the box-vs-box contact generator.
static const uint8_t kBoxBoxNphase[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4 };

// gpunarrowphase cudaSphere.cu: sphereNphase_Kernel(PxU32 numTests,
//   PxReal toleranceLength, 14 device pointers, PxU32 patchBytesLimit,
//   contactBytesLimit, forceBytesLimit) — the sphere/capsule/plane/box primitive
//   contact generator.  Note toleranceLength is the 2nd arg (unlike box-box's last).
static const uint8_t kSphereNphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4 };
// gpunarrowphase cudaGJKEPA.cu: convexPlaneNphase_Kernel(PxU32 numTests, 15
//   device pointers (cmInputs, cmOutputs, shapes, transformCache,
//   contactDistance, materials, contactStream, patchStream, cmManifolds,
//   patchAndContactCounters, touchChangeFlags, patchChangeFlags,
//   startContactPatches, startContactPoints, startContactForces), PxU32
//   patchBytesLimit, contactBytesLimit, forceBytesLimit, PxReal
//   toleranceLength) — the convex/box-vs-plane PCM contact generator (144-byte
//   push blob).
static const uint8_t kConvexPlaneNphase[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4 };

// gpunarrowphase convex-convex core (cudaGJKEPA.cu):
//   convexConvexNphase_stage1Kernel(PxU32 numTests, PxReal toleranceLength,
//     cmInputs*, transformCache*, shapes*, cmManifolds*, tempKeepPairArray*)
static const uint8_t kCvxStage1[] = { 4, 4, 8, 8, 8, 8, 8 };
//   convexConvexNphase_stage2Kernel(PxU32 numTests, PxReal toleranceLength,
//     tempKeepPairsArray*, cmInputs*, cmManifolds*, shapes*, transformCache*, contactDistance*)
static const uint8_t kCvxStage2[] = { 4, 4, 8, 8, 8, 8, 8, 8 };
//   finishContactsKernel(PxU32 numTests, 9 ptrs, bool insertAveragePoint, 6 ptrs, 3 PxU32)
static const uint8_t kFinishContacts[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 1, 8, 8, 8, 8, 8, 8, 4, 4, 4 };
//   compressContactStage1(ptr, PxU32, ptr) / compressContactStage2(2 ptr, u32, 12 ptr, u32)
static const uint8_t kCompress1[] = { 8, 4, 8 };
static const uint8_t kCompress2[] = { 8, 8, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4 };
//   updateFrictionPatches(PxU32 pairCount, const PxU8* startContactPatches,
//     PxU8* startFrictionPatches, PxsContactManagerOutput* outputs) -> 32-byte blob
static const uint8_t kFrictionPatch[] = { 4, 8, 8, 8 };
//   prepareLostFoundPairs_Stage1(const PxU32* inputFlags, PxU32* tempRunsum,
//     PxU32* blockAccumulation, PxU32 numPairs) -> 32-byte blob
static const uint8_t kLostFound1[] = { 8, 8, 8, 4 };
//   prepareLostFoundPairs_Stage2(inputFlags*, tempRunsum*, allOutputManagers*,
//     compactedOutputManagers*, outputManagersPtrs*, lostAndTotalReportedPairsCount*,
//     blockAccumulation*, PxU32 numPairs, contactManagerArray*) -> 72-byte blob
static const uint8_t kLostFound2[] = { 8, 8, 8, 8, 8, 8, 8, 4, 8 };

// gpusolver: rigidSumInternalContactAndJointBatches1(PxgPrePrepDesc*, PxU32 nbBodies)
static const uint8_t kPtrU32[] = { 8, 4 };
// rigidSumInternalContactAndJointBatches2(PxgPrePrepDesc*, PxgSolverCoreDesc*,
//   PxgConstraintPrepareDesc*, PxU32 nbBodies)
static const uint8_t kThreePtrU32[] = { 8, 8, 8, 4 };

// gpusolver preIntegrationTGS.cu: preIntegrationLaunchTGS(PxU32 offset,
//   PxU32 nbSolverBodies, PxReal dt, PxVec3 gravity, PxgSolverBodyData*,
//   PxgSolverBodySleepData*, PxgSolverTxIData*, const PxgBodySim*,
//   const PxNodeIndex*, PxAlignedTransform*, float4* outVel, PxU32* solverBodyIndices,
//   bool skipGravityApplication).  PxVec3 by value = 12 bytes.
static const uint8_t kPreIntegrateTGS[] = { 4, 4, 4, 12, 8, 8, 8, 8, 8, 8, 8, 8, 1 };

// gpusimulationcontroller particlesystem.cu (P6.0 PBD particle BDA):
//   ps_preIntegrateLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, PxVec3 gravity, PxReal dt,
//     bool isTGS, bool externalForcesEveryTgsIterationEnabled)
//   PxVec3 by value = 12 bytes -> 40-byte blob (two 1-byte bools at 32/33).
static const uint8_t kPsPreIntegrate[] = { 8, 8, 12, 4, 1, 1 };

// P9.13b: the DIFFUSE twin, PxgParticleSystemCore.cpp:2716-2722.  The SAME first
// four arguments and NEITHER of the two trailing bools -- 32 bytes, not 40.  A
// port that reuses kPsPreIntegrate here reads two bytes of nothing as isTGS and
// externalForcesEveryTgsIterationEnabled, which the diffuse kernel does not have.
//   ps_preDiffuseIntegrateLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, PxVec3 gravity, PxReal dt)
static const uint8_t kPsPreDiffuseIntegrate[] = { 8, 8, 12, 4 };
//   ps_integrateLaunch(PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, PxReal dt, PxReal epsilonSq)
//     -> 24-byte blob.
static const uint8_t kPsIntegrate[] = { 8, 8, 4, 4 };
//   ps_updateUserBufferLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems) — the __global__ takes 2 pointers, but
//     the launch site (copyUnsortedArrayToUserBuffer) passes a 3rd PxU32 `count`
//     (unused by the kernel), so the marshalled pack is {8,8,4} -> 24-byte blob.
static const uint8_t kPsUpdateUserBuffer[] = { 8, 8, 4 };
// P9.1a:
//   ps_updateMaterials(const PxgParticleSystem* particleSystems,
//                      const PxU32* activeParticleSystems,
//                      const PxsPBDMaterialData* pbdMaterials,
//                      const PxReal invTotalDt)   [invTotalDt is a dead param]
//   -> three device pointers + one float = 28 bytes, rounded to the 8-alignment
//   -> 32-byte blob.  hostPtrMask 0 (all three are plain device pointers).
static const uint8_t kPsUpdateMaterials[] = { 8, 8, 8, 4 };
//   ps_updateUnsortedArrayLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems) — user-buffer -> unsorted ingest.
//     Two device pointers -> 16-byte blob (same shape as kTwoPtr).
static const uint8_t kPsUpdateUnsorted[] = { 8, 8 };

// gpusimulationcontroller FEMCloth.cu (P7.0 FEMCloth free-fall BDA):
//   cloth_preIntegrateLaunch(PxgFEMCloth* femCloths, const PxU32* activeIds,
//     PxVec3 gravity, PxReal dt, bool isTGS, PxReal* speculativeCCDContactOffset,
//     bool externalForcesEveryTgsIterationEnabled, bool adaptiveCollisionPairUpdate,
//     PxU8* updateContactPairs, PxU32* VTContactCounts, PxU32* EEContactCounts)
//     PxVec3 by value = 12 -> natural-alignment blob = 80 bytes.
static const uint8_t kClothPreIntegrate[] = { 8, 8, 12, 4, 1, 8, 1, 1, 8, 8, 8 };
//   cloth_finalizeVelocitiesLaunch(PxgFEMCloth* femCloths, const PxU32* activeId,
//     PxReal invDt, PxReal dt, bool alwaysRunVelocityAveraging) -> 32-byte blob (5.12
//     renamed invTotalDt to invDt; the pack is unchanged).
static const uint8_t kClothFinalizeVel[] = { 8, 8, 4, 4, 1 };
//   cloth_sleeping(PxgFEMCloth* femCloths, PxU32 numActiveCloths, const PxU32*
//     activeId, PxReal dt, PxReal resetCounter, PxReal* wakeCounters,
//     PxU32* stateChangedMask) -> 48-byte blob (activeId 8-aligned after the PxU32).
static const uint8_t kClothSleeping[] = { 8, 4, 8, 4, 4, 8, 8 };
// stateChangedMask (argument 6) of cloth_sleeping and sb_sleeping is
// core->getActive{Cloth,SB}StateChangedMap().getWords() (PxgFEMClothCore.cpp:1216,
// PxgSoftBodyCore.cpp:950): a PxBitMapPinned, pinned HOST memory that the kernel
// writes through -- legal under CUDA's unified addressing, a CPU address to the GPU
// here.  An AMD RX 9070 XT page-faulted on exactly that write (sb_sleeping); llvmpipe
// cannot show it, its device addresses equal the CPU addresses.
static const uint32_t kSleepingHostPtrMask = 1u << 6;
// P9.19, the damping trio (PxgFEMClothCore::applyDamping, :2023).  Three rows and
// NOT one: the three kernels take three different packs, and the two accumulators
// differ only by the materials pointer -- exactly the shape that invites reusing
// one row and shifting dt by eight bytes.
//   cloth_accumulateInPlaneDampingDeltaVelocity(PxgFEMCloth* femCloths,
//     const PxU32* activeId, const PxsDeformableSurfaceMaterialData* clothMaterials,
//     PxReal dt) -> 32-byte blob.
static const uint8_t kClothInPlaneDamp[] = { 8, 8, 8, 4 };
//   cloth_accumulateBendingDampingDeltaVelocity(PxgFEMCloth* femCloths,
//     const PxU32* activeId, PxReal dt) -> 24-byte blob.
static const uint8_t kClothBendingDamp[] = { 8, 8, 4 };
//   cloth_applyAccumulatedDeltaVelocity(PxgFEMCloth* femCloths,
//     const PxU32* activeId) -> 16-byte blob.
static const uint8_t kClothApplyDamp[] = { 8, 8 };

// gpusimulationcontroller FEMCloth.cu (P7.1 FEMCloth in-plane membrane energy solve):
//   cloth_solveNonSharedTriangleEnergyLaunch(PxgFEMCloth* femCloths, const PxU32*
//     activeFEMCloths, const PxsDeformableSurfaceMaterialData* clothMaterials,
//     PxReal dt, PxU32 partitionId, bool isTGS)  -- launch site
//     PxgFEMClothCore.cpp:1556; the cluster twin
//     cloth_solveNonSharedTriangleEnergyClusterLaunch (:1573) shares the pack
//     (clusterStartId in place of partitionId).  Three device pointers + PxReal +
//     PxU32 + bool -> natural-alignment blob = 40 bytes.
static const uint8_t kClothSolveTriEnergy[] = { 8, 8, 8, 4, 4, 1 };

// gpusimulationcontroller FEMCloth.cu (P7.1 tranche 2 FEMCloth triangle-pair
// shared-energy + bending solve):
//   cloth_solveTrianglePairEnergyLaunch(PxgFEMCloth* gFEMCloths, const PxU32*
//     activeFEMCloths, const PxsDeformableSurfaceMaterialData* clothMaterials,
//     PxReal dt, PxU32 partitionId, bool isSharedTrianglePair, bool isTGS)  --
//     launch site PxgFEMClothCore.cpp:1617; the cluster twin
//     cloth_solveTrianglePairEnergyClusterLaunch (:1637) shares the pack
//     (firstClusterId in place of partitionId).  Three device pointers + PxReal +
//     PxU32 + two bools (@32/@33) -> natural-alignment blob = 40 bytes.
static const uint8_t kClothSolveTriPairEnergy[] = { 8, 8, 8, 4, 4, 1, 1 };
//   cloth_averageTrianglePairVertsLaunch(PxgFEMCloth* gFEMCloths, const PxU32*
//     activeFEMCloths, PxReal invDt, bool isSharedPartition)  -- launch site
//     PxgFEMClothCore.cpp:1668.  Two device pointers + PxReal + bool -> 24-byte
//     blob (bool @20, rounded to the 8-alignment).
static const uint8_t kClothAvgPairVerts[] = { 8, 8, 4, 1 };

// gpusimulationcontroller FEMCloth rigid-attachment kernels, PhysX 5.12:
//   cloth_rigidAttachmentPrepareLaunch(PxgFEMCloth* clothes,
//     PxgDeformableAttachment* rigidAttachments, PxU32* activeRigidAttachments,
//     const PxU32* rigidAttachmentRigidRefCounts, PxNodeIndex* rigidAttachmentIds,
//     PxU32 numRigidAttachments, PxgRigidDbAttachmentBlock* attachmentBlocks,
//     const PxgPrePrepDesc* preDesc, const PxgConstraintPrepareDesc* prepareDesc,
//     const PxgSolverSharedDescBase* sharedDesc, float4* rigidDeltaVel)  -- launch site
//   PxgFEMClothCore prepRigidAttachmentBlocks.  Five pointers, PxU32 @40, five pointers
//   realigned to @48 -> 88-byte blob (the softbody twin's pack, kept as its own row).
static const uint8_t kClothRigidAttachPrep[] = { 8, 8, 8, 8, 8, 4, 8, 8, 8, 8, 8 };
//   cloth_queryRigidClothAttachmentReferenceCountLaunch(PxgFEMCloth* clothes,
//     PxgRigidDbAttachmentBlock* attachmentBlocks, const PxU32 numAttachments)  (new in
//   5.12) -> two pointers + PxU32 @16 = 24-byte blob.
static const uint8_t kClothRigidAttachQuery[] = { 8, 8, 4 };
//   cloth_solveRigidClothAttachmentLaunch(PxgFEMCloth* clothes,
//     PxgRigidDbAttachmentBlock* attachmentBlocks, const PxU32 numAttachments,
//     PxgPrePrepDesc*, PxgSolverCoreDesc*, PxgArticulationCoreDesc*, float4* solverBodyVelPool,
//     const PxReal dt, const PxReal biasCoefficient, float4* rigidDeltaVel,
//     bool isVelocityIteration, bool isTGS)  -- one kernel for PGS and TGS since 5.12 (the
//   TGS twin is gone).  PxU32 @16, pointers @24..@48, PxReals @56/@60, pointer @64, bools
//   @72/@73 -> 80-byte blob.
static const uint8_t kClothRigidAttachSolve[] = { 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 1, 1 };
// gpusimulationcontroller softbody-vs-rigid ATTACHMENT, PhysX 5.12 (softBodyGM.cu):
//   sb_rigidAttachmentPrepareLaunch(PxgSoftBody*, PxgDeformableAttachment* rigidAttachments,
//     PxU32* activeRigidAttachments, const PxU32* rigidAttachmentRigidRefCounts,
//     PxNodeIndex* rigidAttachmentIds, PxU32 numRigidAttachments,
//     PxgRigidDbAttachmentBlock* attachmentBlocks, PxgPrePrepDesc*, PxgConstraintPrepareDesc*,
//     PxgSolverSharedDescBase*, float4* rigidDeltaVel)  -- launch site PxgSoftBodyCore.cpp
//   prepRigidAttachmentBlocks.  Five pointers, PxU32 @40, five pointers realigned to @48
//   -> 88-byte blob.
static const uint8_t kSbRigidAttachPrep[] = { 8, 8, 8, 8, 8, 4, 8, 8, 8, 8, 8 };
//   sb_queryRigidSoftAttachmentReferenceCountLaunch(PxgSoftBody*, PxgRigidDbAttachmentBlock*,
//     const PxU32 numAttachments) (new in 5.12) and sb_querySoftBodyAttachmentReference-
//   CountLaunch(PxgSoftBody*, PxgDbDbAttachmentBlock*, const PxU32 numAttachments) (new):
//   two pointers + PxU32 @16 -> 24-byte blob each.  Own rows, kept apart.
static const uint8_t kSbRigidAttachQuery[] = { 8, 8, 4 };
static const uint8_t kSbSoftBodyAttachQuery[] = { 8, 8, 4 };
//   sb_solveRigidSoftAttachmentLaunch(PxgSoftBody*, PxgRigidDbAttachmentBlock*,
//     const PxU32 numAttachments, PxgPrePrepDesc*, PxgSolverCoreDesc*, PxgArticulationCoreDesc*,
//     float4* solverBodyVelPool, const PxReal dt, const PxReal biasCoefficient,
//     float4* rigidDeltaVel, bool isVelocityIteration, bool isTGS)  -- one kernel for PGS and
//   TGS since 5.12 (the TGS twin and its separate 11-argument pack, P9.76b, are gone).
//   PxU32 @16, pointers @24..@48, PxReals @56/@60, pointer @64, bools @72/@73 -> 80 bytes.
static const uint8_t kSbRigidAttachSolve[] = { 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 1, 1 };

// gpusimulationcontroller FEMClothExternalSolve.cu apply-external-deltas, PhysX 5.12:
//   cloth_applyExternalDeltasLaunch(PxgFEMCloth* femClothes, const PxU32*
//     activeClothes, PxReal dt, bool isVelocityIteration)  -- launch
//   PxgFEMClothCore::applyExternalDelta.  Two device pointers + PxReal @16 + bool @20 ->
//   24-byte blob (5.12 added the bool in the 5.6.1 tail pad).
static const uint8_t kClothApplyExtDeltas[] = { 8, 8, 4, 1 };

// gpunarrowphase femClothMidPhase.cu (P7.1 tranche 4a cloth-vs-primitive contact
// GENERATION — the broadphase->midphase pass):
//   cloth_midphaseGenerateVertexPairsLaunch(PxU32 numWorkItems,
//     PxReal tolerenceLength, const PxgContactManagerInput* cmInputs,
//     const PxsCachedTransform* transformCache, const PxBounds3* bounds,
//     const PxReal* contactDistance, const PxgShape* gpuShapes,
//     const PxgFEMCloth* femClothes, uint4* stackPtr, PxU32* midphasePairsNum)
//   -- launch site PxgNarrowphaseCore.cpp:6317.  PxU32 + PxReal (@0/@4) + eight
//   device pointers -> natural-alignment blob = 72 bytes.
static const uint8_t kClothMidphaseVertPairs[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 8 };
//   cloth_planeVertContactGenLaunch / cloth_SphereVertexContactGenLaunch /
//   cloth_boxVertexContactGenLaunch share the arg pack (femClothPrimitives.cu, 5.12):
//   (PxU32 numWorkItems, const PxgContactManagerInput* cmInputs,
//   const PxsCachedTransform* transformCache, const PxReal* contactDistance,
//   const PxReal* restDistance, const PxgShape* gpuShapes,
//   const PxgFEMCloth* femClothes, const PxNodeIndex* shapeToRigidRemapTable,
//   PxgRigidDbContactWriter writer).  5.12 dropped the filterPairs / nbFilterPairs
//   pair (the filter now lives on the cloth, PxgFEMCloth::mRigidSurfaceFilterPairs).
//   The writer is passed BY VALUE (nine device pointers + PxU32 maxNumContacts +
//   4B tail pad = 80 bytes, sizeof(PxgRigidDbContactWriter)); paramAlign(80) = 16 and
//   the seven pointers end at 64, so the writer sits at @64 -> 144-byte blob.
static const uint8_t kClothTriMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 4 };
// P9.15d / 5.12: cloth_boxTriangle / convex / convexVertex / SphereContactGenLaunch,
// thirteen arguments: (PxReal, nine pointers, PxU32 stackSizeBytes @80,
// stackSizeNeededOnDevice @88, PxgRigidDbContactWriter by value (80 B) @96 -- 96 is
// 16-aligned, so no pad) -> 176-byte blob.  5.6.1 had the two filter arguments between
// midphasePairsNum and stackSizeBytes.
static const uint8_t kClothBoxTriCg[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 80 };
static const uint8_t kClothVertContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpunarrowphase softbodyPrimitives.cu:1655 (P7.1 tranche 4b-1 cloth-vs-rigid
// contact SORT / reorder):
//   fem_reorderRigidContactsLaunch(const float4* contacts, const float4* normalpens,
//     const float4* barycentrics, PxgDeformablePairInfo* contactInfos,
//     const PxU16* contactMaterials, const PxU32* numContacts, const PxU32* remapByRigid,
//     float4* sortedContacts, float4* sortedNormalPens, float4* sortedBarycentrics,
//     PxgDeformablePairInfo* sortedContactInfos, PxU16* sortedContactMaterials,
//     PxU64* sortedRigidIds)   (5.12: the two PxU16 material streams are new)
//   -> 13 device pointers = 104-byte blob.  Launch site PxgFEMCore::reorderRigidContacts().
static const uint8_t kFemReorderRSContacts[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller FEMCloth-vs-rigid contact PREPARE + SOLVE, PhysX 5.12:
//   cloth_rigidContactPrepareLaunch(PxgFEMCloth* femClothes, float4* contacts_restW,
//     float4* normalPens, float4* barycentrics, const PxgDeformablePairInfo* contactInfos,
//     PxU32* numContacts, PxgRigidDbContactBlock* contactBlocks, PxgPrePrepDesc* preDesc,
//     PxgConstraintPrepareDesc* prepareDesc, float2* rigidLambdaNs, const PxReal invDt,
//     PxgSolverSharedDescBase* sharedDesc, bool isTGS)  -- launch site
//   PxgFEMClothCore prepRigidContactConstraint.  Ten device pointers + PxReal (@80) +
//   device pointer (@88) + bool (@96) -> 104-byte blob (the 5.6.1 pack shape).
static const uint8_t kClothRigidContactPrep[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 1 };
//   cloth_queryRigidClothContactReferenceCountLaunch(PxgFEMCloth* femClothes,
//     PxgDeformablePairInfo* contactInfos, const float4* barycentrics,
//     PxgRigidDbContactBlock* contactBlocks, PxU32* numContacts, PxgPrePrepDesc*,
//     PxgSolverCoreDesc*, PxgArticulationCoreDesc*, float4* solverBodyVelPool,
//     const PxReal dt, float2* appliedForces, PxU32* rigidBodyRefCounts, bool isTGS,
//     bool isVelocityIteration)  -- one kernel for PGS and TGS since 5.12.  Nine pointers +
//   PxReal (@72) + two pointers (@80/@88) + bools (@96/@97) -> 104-byte blob.
static const uint8_t kClothRigidContactQuery[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 1, 1 };
//   cloth_solveRigidClothCollisionLaunch(PxgFEMCloth* femClothes,
//     const PxgDeformablePairInfo* contactInfos, const PxU16* contactRigidMaterials,
//     const float4* barycentrics, PxgRigidDbContactBlock* contactBlocks, PxU32* numContacts,
//     PxgPrePrepDesc*, PxgSolverCoreDesc*, PxgArticulationCoreDesc*, float4* solverBodyVelPool,
//     float4* rigidDeltaVel, float2* appliedForces, PxU32* rigidBodyRefCounts,
//     const PxReal dt, PxsDeformableSurfaceMaterialData* materials,
//     const PxsMaterialData* rigidBodyMaterials, bool isTGS, bool isVelocityIteration)
//   -- one kernel for PGS and TGS since 5.12.  Thirteen pointers + PxReal (@104) + two
//   pointers (@112/@120) + bools (@128/@129) -> 136-byte blob.
static const uint8_t kClothRigidContactSolve[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 1, 1 };

// gpunarrowphase femClothClothMidPhase.cu (P7.2 tranche 1 cloth SELF-collision midphase
// + contact GENERATION):
//   cloth_selfCollisionMidphase{VT,EE}Launch(PxU32 maxContacts, const PxU32*
//     activeClothes, const PxReal* contactDistance, const PxgFEMCloth* clothes,
//     const PxU8* updateContactPairs, PxgDeformablePairInfo* outContactInfo,
//     PxU32* totalContactCount)  -- 5.12 (VT and EE share the pack; the clothClothPairs /
//   numClothClothPairs arguments are gone).  PxU32 (@0) + six device pointers @8..@48
//   -> 56-byte blob.
static const uint8_t kClothSelfCollisionMidphase[] = { 4, 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller FEMCloth cloth-vs-cloth contact prepare + count + solve +
// validity (PhysX 5.12; the contacts are PxgDeformablePairInfo since 5.12):
//   cloth_clothContactPrepareLaunch(PxgFEMCloth* clothes,
//     PxgDeformablePairInfo* contactInfos, PxU32* numContacts, PxU32 maxContacts,
//     PxsDeformableSurfaceMaterialData* clothMaterials, const PxU8* updateContactPairs)
//   -- launch site PxgFEMClothCore.cpp:505.  Three device pointers + PxU32 (@24) + two
//   device pointers -> natural-alignment blob = 48 bytes (the PxU32 4-byte tail-pad
//   realigns the following pointer).
static const uint8_t kClothClothContactPrep[] = { 8, 8, 8, 4, 8, 8 };
//   cloth_queryClothClothContact{VT,EE}CountLaunch(PxgFEMCloth* cloths,
//     PxgDeformablePairInfo* contactInfos, PxU32* numContacts)  -- launch site
//   PxgFEMClothCore.cpp:1983 (VT and EE share the pack).  Three device pointers = 24-byte blob.
static const uint8_t kClothClothContactQuery[] = { 8, 8, 8 };
//   cloth_solveClothClothDelta{VT,EE}Launch(PxgFEMCloth* cloths,
//     const PxgDeformablePairInfo* contactInfos, PxU32* numContacts, PxReal dt,
//     bool isVelocityIteration)  -- launch site PxgFEMClothCore::solveClothContacts-
//   OutputClothDelta (VT and EE share the pack).  Three device pointers + PxReal (@24) +
//   bool (@28) -> 32-byte blob (5.12 added the bool in the 5.6.1 tail pad).
static const uint8_t kClothClothContactSolve[] = { 8, 8, 8, 4, 1 };
//   cloth_updateClothContactValidityLaunch(PxgFEMCloth* femCloths, const PxU32* activeIds,
//     bool adaptiveCollisionPairUpdate, bool forceUpdateClothContactPairs,
//     const PxU8* updateContactPairs, PxU32* VTContactCount, PxU32* EEContactCount,
//     PxReal dt)  -- launch site PxgFEMClothCore.cpp:652.  Two device pointers + two bools
//   (@16/@17) + three device pointers + PxReal (@48) -> natural-alignment blob = 56 bytes.
static const uint8_t kClothUpdateContactValidity[] = { 8, 8, 1, 1, 8, 8, 8, 4 };

// gpusimulationcontroller FEMCloth.cu:338 (P7.2 tranche 3a cloth BVH bottom-up refit):
//   cloth_refitBoundLaunch(PxgFEMCloth* gFemClothes, const PxU32* activeFemCloths,
//     const PxU32 nbActiveFemCloths, PxReal* contactDists,
//     PxReal* speculativeCCDContactOffset, PxBounds3* boundArray, const PxU32* elemIndex,
//     const PxReal nbCollisionPairUpdatesPerTimestep, const PxU8* updateContactPairs)
//   -- launch site PxgFEMClothCore.cpp:563.  Two device pointers + PxU32 (@16, its
//   4-byte tail-pad realigning the next pointer to @24) + four device pointers +
//   PxReal (@56, likewise tail-padded) + device pointer (@64) -> natural-alignment
//   blob = 72 bytes.
static const uint8_t kClothRefitBound[] = { 8, 8, 4, 8, 8, 8, 8, 4, 8 };

// gpusimulationcontroller softBodyGM.cu:72 (P8.0 SOFTBODY / FEM-volume free-fall BDA):
//   sb_gm_preIntegrateLaunch(PxgSoftBody* softbodies, const PxU32* activeId,
//     PxVec3 gravity, PxReal dt, bool isTGS, PxReal* speculativeCCDContactOffset,
//     bool externalForcesEveryTgsIterationEnabled)  -- launch site
//   PxgSoftBodyCore.cpp:165.  Two device pointers + PxVec3 by value (12) + PxReal
//   (@28) + bool isTGS (@32) + device pointer (@40, after the isTGS 4-byte tail-pad
//   realigns to 8) + bool externalForces (@48) -> natural-alignment blob = 56 bytes.
static const uint8_t kSbPreIntegrate[] = { 8, 8, 12, 4, 1, 8, 1 };

// gpusimulationcontroller softBody.cu:99 (P8.0 tranche 2 softbody BVH bottom-up refit):
//   sb_refitBoundLaunch(PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies,
//     const PxU32 nbActiveSoftBodies, PxReal* bpContactDistance, PxReal* npContactDistance,
//     PxReal* speculativeCCDContactOffset, PxBounds3* boundArray, const PxU32* elemIndex)
//   -- launch site PxgSoftBodyCore.cpp:284.  Two device pointers + PxU32 (@16, its 4-byte
//   tail-pad realigning the next pointer to @24) + five device pointers -> natural-alignment
//   blob = 64 bytes.
static const uint8_t kSbRefitBound[] = { 8, 8, 4, 8, 8, 8, 8, 8 };

// gpusimulationcontroller softBodyGM.cu (P8.0 tranche 3 — the rest of the softbody
// free-fall chain):
//   sb_gm_stepSoftbodyLaunch(const PxgSoftBody* softbodies, const PxU32* activeId,
//     const PxReal dt, const PxVec3 gravity, const bool
//     externalForcesEveryTgsIterationEnabled)  -- launch site PxgSoftBodyCore.cpp:2637.
//   Two device pointers + PxReal (@16) + PxVec3 by value (12, 4-byte aligned -> @20..32)
//   + bool (@32) -> 33, rounded up to the pointer alignment -> 40-byte blob.
static const uint8_t kSbStepSoftbody[] = { 8, 8, 4, 12, 1 };
//   sb_gm_finalizeVelocitiesLaunch(PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies,
//     const PxReal invDt, const PxReal dt, const bool alwaysRunVelocityAveraging,
//     const PxU32 nbPosIters)  -- PhysX 5.12 (velocityScale became nbPosIters).  Two device
//   pointers + two PxReal (@16/@20) + bool (@24) + PxU32 realigned to @28 -> 32-byte blob.
static const uint8_t kSbFinalizeVelocities[] = { 8, 8, 4, 4, 1, 4 };
//   sb_sleeping(PxgSoftBody* softBodies, const PxU32 numActiveSoftBodies,
//     const PxU32* activeId, const PxReal dt, const PxReal resetCounter,
//     PxReal* wakeCounters, PxU32* stateChangedMask)  -- launch site
//   PxgSoftBodyCore.cpp:955.  Device pointer + PxU32 (@8, its 4-byte tail-pad realigning
//   the next pointer to @16) + device pointer + two PxReal (@24/@28) + two device
//   pointers (@32/@40) -> 48-byte blob.  Same shape as the cloth kClothSleeping row.
static const uint8_t kSbSleeping[] = { 8, 4, 8, 4, 4, 8, 8 };

// gpusimulationcontroller softBodyGM.cu (P8.0 tranche 4 — the softbody FEM-volume solve
// bracket):
//   sb_gm_zeroTetMultipliers(PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies)
//   -- launch site PxgSoftBodyCore.cpp:198.  Two device pointers -> 16-byte blob.
static const uint8_t kSbZeroTetMultipliers[] = { 8, 8 };
//   sb_gm_cp_averageVertsLaunch / sb_gm_applyDeformationDeltasLaunch(PxgSoftBody*,
//     const PxU32* activeSoftbodies, const PxReal invDt): two device pointers + PxReal (@16)
//   -> 24-byte blob.  (sb_gm_applyExternalDeltasLaunch shared this row until PhysX 5.12
//   appended its isVelocityIteration; it has its own row below now.)
static const uint8_t kSbApplyExternalDeltas[] = { 8, 8, 4 };
//   sb_gm_applyExternalDeltasLaunch(PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies,
//     const PxReal invDt, bool isVelocityIteration)  -- PhysX 5.12.  bool @20 -> 24 bytes.
static const uint8_t kSbApplyExternalDeltasVel[] = { 8, 8, 4, 1 };
//   sb_gm_cp_solveTetrahedronsPartitionLaunch(PxgSoftBody* gSoftbodies,
//     const PxU32* activeSoftbodies, const PxU32 numActiveSoftbodies, const PxReal invDt,
//     const PxU32 partitionId, bool isTGS, bool isFirstIteration,
//     PxsDeformableVolumeMaterialData* materials)  -- launch site PxgSoftBodyCore.cpp:1202.
//   Two device pointers + three 4-byte scalars (@16/@20/@24) + two bools (@28/@29) + a
//   device pointer realigned to @32 -> 40-byte blob (P8.0 tranche 6).
static const uint8_t kSbSolveTetraPartition[] = { 8, 8, 4, 4, 4, 1, 1, 8 };
//   sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch(PxgSoftBody* gSoftbodies,
//     const PxU32* activeSoftbodies, const PxU32 numActiveSoftbodies, const PxReal invDt,
//     bool isTGS, PxsDeformableVolumeMaterialData* materials)  -- launch site
//   PxgSoftBodyCore.cpp:1245.  Two device pointers + two 4-byte scalars (@16/@20) + a bool
//   (@24) + a device pointer realigned to @32 -> 40-byte blob (P9.95f).
static const uint8_t kSbSolveTetraJacobi[] = { 8, 8, 4, 4, 1, 8 };
//   sb_gm_updateTetrahedraRotationsLaunch / sb_updateTetrahedraRotationsLaunch(
//     PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies)  -- launch sites
//   PxgSoftBodyCore.cpp:747 and :790.  Same two-device-pointer pack as
//   sb_gm_zeroTetMultipliers -> 16-byte blob (P8.0 tranche 5).
//   sb_gm_cp_averageVertsLaunch / sb_gm_applyDeformationDeltasLaunch(
//     PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies, const PxReal invDt)
//   -- launch sites PxgSoftBodyCore.cpp:1301 and :1270.  Same pack as
//   sb_gm_applyExternalDeltas -> 24-byte blob (P8.0 tranche 7).
//   sb_gm_updateTetModelVertsLaunch(PxgSoftBody* gSoftbodies,
//     const PxU32* activeSoftbodies)  -- launch site PxgSoftBodyCore.cpp:830.  Same
//   two-device-pointer pack as sb_gm_zeroTetMultipliers -> 16-byte blob (P8.0 tranche 7).

// gpunarrowphase softbodyMidPhase.cu (P8.2 tranche a — the softbody-vs-rigid midphase):
//   sb_midphaseGeneratePairsLaunch(PxU32 numTests, PxReal toleranceLength,
//     const PxgContactManagerInput* cmInputs, const PxsCachedTransform* transformCache,
//     const PxBounds3* bounds, const PxReal* contactDistance, const PxgShape* gpuShapes,
//     const PxgSoftBody* softbodies, PxU32 stackSizeBytes, PxU8* stackPtr,
//     PxU32* midphasePairsNum)  -- launch site PxgNarrowphaseCore.cpp:4223.  Two 4-byte
//   scalars (@0/@4), six device pointers (@8..@48), a PxU32 (@56), then two pointers
//   realigned to @64/@72 -> 80-byte blob.
static const uint8_t kSbMidphasePrimitives[] = { 4, 4, 8, 8, 8, 8, 8, 8, 4, 8, 8 };
//   sb_primitiveContactGenLaunch(PxReal tolerenceLength, const PxgContactManagerInput*,
//     const PxsCachedTransform*, const PxReal* contactDistance, const PxReal* restDistance,
//     const PxgShape*, const PxgSoftBody*, const PxNodeIndex* shapeToRigidRemapTable,
//     PxU8* stackPtr, PxU32* midphasePairsNum, PxU32 stackSizeBytes,
//     PxU32* stackSizeNeededOnDevice, PxgRigidDbContactWriter writer)  -- 5.12 (the
//   softBodyRigidPairs / numSoftBodyRigidPairs filter arguments are gone).  The writer is
//   passed BY VALUE (80 B, so paramAlign gives it 16-byte alignment) and lands at @96; the
//   blob is 176 bytes -- over Vulkan's GUARANTEED 128-byte push-constant minimum.  llvmpipe
//   reports maxPushConstantsSize = 256, so it fits here.
static const uint8_t kSbPrimitiveContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 80 };
//   sb_other_contact_remap_to_simLaunch(const PxgSoftBody*, PxU32 maxNumContacts,
//     const float4* point, float4* outBarycentric, PxgFemOtherContactInfo* outContactInfo,
//     PxU32* totalContactCount, const PxU32* prevContactCount)  -- launch site
//   PxgNarrowphaseCore.cpp:4100.  8@0, 4@8, then five pointers realigned to @16..@48
//   -> 56-byte blob.
static const uint8_t kSbContactRemapToSim[] = { 8, 4, 8, 8, 8, 8, 8 };
//   sb_reorderPSContactsLaunch(ten device pointers)  -- launch site
//   PxgSoftBodyCore.cpp:698 -> 80-byte blob.
static const uint8_t kSbReorderPsContacts[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };

// gpunarrowphase softbodySoftbodyMidPhase.cu (P8.4 tranche a — the softbody SELF-collision
// midphase):
//   sb_selfCollisionMidphaseGeneratePairsLaunch(const PxU32* activeSoftbodies,
//     const PxReal* contactDistance, const PxgSoftBody* softbodies,
//     PxgDbDbContactWriter writer)  -- launch site PxgSoftBodyCore.cpp.  The writer
//   is passed BY VALUE; sizeof(PxgDbDbContactWriter) = 56 (5.12; six device pointers + PxU32
//   maxContacts + 4 tail pad), so paramAlign gives it 8-byte alignment and it lands at @24
//   -> 80-byte blob.  The launch is 2D in the GRID (x = SB_SBMIDPHASE = 1024,
//   y = nbActiveSelfCollisionSoftbodies); the bridge forwards both.
static const uint8_t kSbSelfCollisionMidphase[] = { 8, 8, 8, 56 };

// gpunarrowphase softbody-vs-SOFTBODY midphase (P8.9) — the WHOLE softbody-vs-softbody
// narrowphase, one kernel:
//   sb_sbMidphaseGeneratePairsLaunch(PxReal toleranceLength, cmInputs*, transformCache*,
//   bounds*, contactDistance*, gpuShapes*, softbodies*, PxgDbDbContactWriter writer) (5.12)
//   -- launch site PxgNarrowphaseCore.cpp:4443.  PxReal @0, six pointers realigned to
//   @8..@48, then the 56-byte writer (paramAlign 8) at @56 -> 112-byte blob.
//   The launch is 3D in the GRID (x = SB_SBMIDPHASE = 1024, y = numTests, z = 2); the bridge
//   forwards all three, and z is the bidirectional A->B / B->A flip, not padding.
static const uint8_t kSbSbMidphase[] = { 4, 8, 8, 8, 8, 8, 8, 56 };

// gpunarrowphase softbody-vs-TRIANGLE-MESH midphase (P8.10 step 1):
//   sb_meshMidphaseGeneratePairsLaunch(PxReal toleranceLength, cmInputs*, transformCache*,
//   bounds*, contactDistance*, gpuShapes*, softbodies*, PxU32 stackSizeBytes, stackPtr*,
//   midphasePairsNum*) -- launch site PxgNarrowphaseCore.cpp:5037.  PxReal @0, six pointers
//   realigned to @8..@48, PxU32 @56, then a pointer realigned to @64 and @72 -> 80-byte blob.
//   The launch is 2D in the GRID (x = SB_SBMIDPHASE = 1024, y = numTests).
static const uint8_t kSbMeshMidphase[] = { 4, 8, 8, 8, 8, 8, 8, 4, 8, 8 };

// gpunarrowphase softbody-vs-TRIANGLE-MESH contact gen (P8.10 step 2):
//   sb_meshContactGenLaunch(PxReal tolerenceLength, cmInputs*, transformCache*,
//   contactDistance*, restDistance*, gpuShapes*, softbodies*, shapeToRigidRemapTable*,
//   stackPtr*, midphasePairsNum*, PxU32 stackSizeBytes, stackSizeNeededOnDevice*,
//   PxgRigidDbContactWriter writer) -- 5.12.  This is BYTE-IDENTICAL to
//   sb_primitiveContactGenLaunch's pack: same thirteen arguments, same order, same sizes ->
//   the same 176-byte blob.  Kept as its own row rather than aliased, so a future divergence
//   upstream shows up here.
static const uint8_t kSbMeshContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 80 };

// gpunarrowphase softbody-vs-HEIGHTFIELD contact gen (P9.81 step 2):
//   sb_heightfieldContactGenLaunch(PxReal tolerenceLength, cmInputs*, transformCache*,
//   contactDistance*, restDistance*, gpuShapes*, softbodies*, shapeToRigidRemapTable*,
//   stackPtr*, midphasePairsNum*, PxU32 stackSizeBytes, stackSizeNeededOnDevice*,
//   PxgFEMContactWriter writer) -- launch site PxgNarrowphaseCore.cpp:5441.
//
// THIRTEEN arguments, not the mesh sibling's fifteen: this signature has no
// filterPairs/nbFilterPairs, so the blob is 176 bytes and not 192.  Aliasing
// kSbMeshContactGen here would push sixteen bytes of the wrong thing into the writer
// and leave every contact pointer shifted -- the exact failure P9.77's
// check_launch_abi.py was written to catch, which is why this gets its own row.
static const uint8_t kSbHfContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 80 };

// gpunarrowphase rigid TRIMESH-vs-PLANE narrowphase (P9.82):
//   trimeshPlaneNarrowphase(PxReal toleranceLength, cmInputs*, cmOutputs*, shapes*,
//   transformCache*, contactDistance*, materials*, multiManifold*, contactStream*,
//   patchStream*, patchAndContactCounters*, touchChangeFlags*, patchChangeFlags*,
//   startContactPatches*, startContactPoints*, startContactForces*,
//   PxU32 patchBytesLimit, PxU32 contactBytesLimit, PxU32 forceBytesLimit,
//   PxReal clusterBias) -- launch site PxgNarrowphaseCore.cpp:1236.
//
// Its HEIGHTFIELD sibling thirty lines later does NOT share this row and must not
// be given it: that pack passes numTests where the kernel declares toleranceLength
// and permutes four of its pointer slots (see engine_reachable_unmapped.txt).  The
// plane pack is the one that matches its kernel.
static const uint8_t kTriPlaneCore[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4 };

// gpunarrowphase mesh-vs-mesh OVERLAP MARKING (P9.83):
//   triangleTriangleOverlaps(PxU32 numWorkItems, cmInputs*, transformCache*,
//   contactDistances*, gpuShapes*, cmOutputs*, PxU8* overlaps)
//   (PxgNarrowphaseCore.cpp:1393-1401).
// Seven arguments, 64 bytes.  cmOutputs is pushed and never read -- by the CUDA
// either, which takes it at :1393 and never names it again; only the SECOND
// kernel of the pair writes outputs.  It still occupies slot @40 and the row has
// to say so, or `overlaps` would land on the output array.
static const uint8_t kTriTriOverlap[] = { 4, 8, 8, 8, 8, 8, 8 };

// gpunarrowphase mesh-vs-mesh CONTACT GENERATION (P9.83b-8):
//   triangleTriangleCollision(PxU32 numWorkItems, cmInputs*, transformCache*,
//   contactDistances*, gpuShapes*, cmOutputs*, PxU8* overlaps, materials*,
//   contactStream*, patchStream*, patchAndContactCounters*, touchChangeFlags*,
//   patchChangeFlags*, startContactPatches*, startContactPoints*,
//   startContactForces*, PxU32 patchBytesLimit, PxU32 contactBytesLimit,
//   PxU32 forceBytesLimit, PxReal clusterBias)
//   (convexMeshMidphase.cu:1290-1311; launch PxgNarrowphaseCore.cpp:1424-1446,
//   numTests blocks of 1024 threads).
// numWorkItems is realigned to @8 by the first pointer, so the blob is 4 + 4 pad +
// 15 x 8 + 3 x 4 + 4 = 144 bytes -- triTriCollisionBda.slang TriTriCollisionParams.
// The host passes touchLostFlags / touchFoundFlags in the two flag slots; the
// names differ, the positions do not.
static const uint8_t kTriTriCore[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4 };

// gpunarrowphase softbody-vs-HEIGHTFIELD midphase (P8.11 step 1):
//   sb_heightfieldMidphaseGeneratePairsLaunch(PxU32 numNPWorkItems, PxReal toleranceLength,
//   cmInputs*, transformCache*, contactDistance*, gpuShapes*, softbodies*,
//   PxU32 stackSizeBytes, stackPtr*, midphasePairsNum*) -- launch site
//   PxgNarrowphaseCore.cpp:5343.  Two PxU32-sized scalars at @0 and @4, five pointers
//   @8..@40, PxU32 @48, then a pointer realigned to @56 and @64 -> 72-byte blob.
static const uint8_t kSbHfMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 4, 8, 8 };

// gpusimulationcontroller FEMCloth TGS substep integrator (P8.12):
//   cloth_stepLaunch(PxgFEMCloth* femCloths, PxU32* activeId, PxReal dt, PxVec3 gravity,
//   bool externalForcesEveryTgsIterationEnabled, bool adaptiveCollisionPairUpdate,
//   bool forceUpdateClothContactPairs, PxU8* updateContactPairs, PxU32* VTContactCount,
//   PxU32* EEContactCount) -- launch site PxgFEMClothCore.cpp:1507.
//   PxVec3 is TWELVE bytes and paramAlign gives it 4, so it lands at @20 and is NOT padded to
//   16; the three bools then pack at @32/@33/@34 and the next pointer realigns to @40.
//   -> 64-byte blob.
static const uint8_t kClothStep[] = { 8, 8, 4, 12, 1, 1, 1, 8, 8, 8 };

// gpunarrowphase cloth-vs-DIFFERENT-cloth midphase, both entry points (P8.16):
//   cloth_differentClothCollision{VT,EE}Launch(PxU32 maxContacts, PxReal toleranceLength,
//   cmInputs*, transformCache*, contactDistance*, gpuShapes*, femClothes*,
//   const PxU8* updateContactPairs, PxgDeformablePairInfo* outContactInfo,
//   PxU32* totalContactCount) -- 5.12 (the clothClothPairs / numClothClothPairs arguments
//   are gone).  Two 4-byte scalars pack at @0/@4, eight pointers @8..@64 -> 72-byte blob.
//   NOT the self-collision pack (kClothSelfCollisionMidphase, 56 bytes): this one is
//   narrowphase-driven (cmInputs/transformCache/gpuShapes instead of activeClothes) and
//   carries toleranceLength.
static const uint8_t kClothDifferentCloth[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 8 };

// gpunarrowphase cloth-vs-COOKED-TRIANGLE-MESH midphase (P8.17 step 1):
//   cloth_meshMidphaseGeneratePairsLaunch(PxReal toleranceLength, cmInputs*, transformCache*,
//   bounds*, contactDistance*, gpuShapes*, femClothes*, PxU32 stackSizeBytes, stackPtr*,
//   midphasePairsNum*) -- launch site PxgNarrowphaseCore.cpp:6581, inside
//   testSDKFemClothTrimesh.  4 @0, six pointers @8..@48, PxU32 @56, then a pointer realigned to
//   @64 and @72 -> 80-byte blob.  This is the same SHAPE as kSbMeshMidphase (femClothes where
//   softbodies was); kept as its own row rather than aliased, so a future divergence upstream
//   shows up here.
static const uint8_t kClothMeshMidphase[] = { 4, 8, 8, 8, 8, 8, 8, 4, 8, 8 };

// gpunarrowphase cloth-vs-COOKED-TRIANGLE-MESH contact gen (P8.17 step 2):
//   cloth_meshContactGenLaunch(PxReal toleranceLength, cmInputs*, transformCache*,
//   contactDistance*, restDistance*, gpuShapes*, femClothes*, shapeToRigidRemapTable*,
//   PxU32 stackSizeBytes, stackPtr*, midphasePairsNum*, stackSizeNeededOnDevice*,
//   PxgRigidDbContactWriter writer) -- 5.12 (the filterPairs / nbFilterPairs pair is gone).
//   NOT kSbMeshContactGen's pack, even though both end in an 80-byte writer: there
//   stackSizeBytes sits AFTER the two stack pointers, here it sits at @64 BEFORE them.
//   Reading one with the other's layout hands the kernel a byte count where a device pointer
//   belongs.  The writer lands at @96 (16-aligned) -> 176-byte blob.  Byte-identical to
//   kClothMeshVertContactGen in 5.12, and kept as its own row like the other twins.
static const uint8_t kClothMeshContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 80 };

// gpunarrowphase cloth-VERTEX-vs-COOKED-TRIANGLE-MESH midphase (P9.26):
//   cloth_midphaseVertexMeshLaunch(PxU32 numWorkItems, PxReal tolerenceLength, cmInputs*,
//   transformCache*, bounds*, contactDistance*, gpuShapes*, femClothes*,
//   PxU32 stackSizeBytes, stackPtr*, midphasePairsNum*) -- launch site
//   PxgNarrowphaseCore.cpp:6724, the vertex half of the same block whose triangle half
//   launches cloth_meshMidphaseGeneratePairsLaunch at :6581.  Two 4-byte scalars @0/@4, six
//   pointers @8..@48, PxU32 @56, two pointers realigned to @64/@72 -> 80-byte blob.
//   Byte-identical to kSbMidphasePrimitives, and kept as its OWN row anyway -- the same
//   reason kClothMeshMidphase is not aliased onto kSbMeshMidphase: an upstream divergence
//   in one of two packs that happen to agree today has to show up HERE, in a row, not as a
//   silent reinterpretation of the other kernel's arguments.  P9.15b is the cautionary
//   case: the cloth TRIANGLE midphase takes the same eleven TYPES as the softbody twin with
//   stackSizeBytes moved to the end.
static const uint8_t kClothVertMeshMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 4, 8, 8 };
// P9.30: the cloth-vs-PARTICLE midphase.  TWELVE arguments, not eleven -- it takes
// the particle-system array as well -- and its ORDER differs from the row above:
// gpuShapes comes THIRD here (PxgNarrowphaseCore.cpp:3579), where the vertex-mesh
// midphase has transformCache and bounds before it.  Same names, different slots.
static const uint8_t kClothPsMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8 };
// P9.39a: sb_psMidphaseGeneratePairsLaunch takes the SAME twelve arguments in the
// SAME order (PxgNarrowphaseCore.cpp params list :3369-3383) with softbodies where
// femClothes is, so the row is identical -- 88 bytes.  Kept as its own array rather
// than aliased: two kernels sharing one row is how a later divergence goes unnoticed.
static const uint8_t kSbPsMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8 };
// sb_psContactGenLaunch (softbodyPrimitives.cu, 5.12): twelve arguments (restDistances
// and the filter pair arguments are gone), ending in the 72-byte
// PxgParticleDbContactWriter (paramAlign 8) at @88 -> 160-byte blob.  Byte-identical to
// kClothPsCg, kept as its own row.
static const uint8_t kSbPsContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 72 };
// sb_particleContactPrepareLaunch (softBody.cu, 5.12): ten pointers, byte-identical to the
// cloth twin's blob -- deliberately its own row rather than an alias, because the two
// kernels are free to diverge and an alias would hide it.
static const uint8_t kSbPsPrepare[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };
// sb_querySBParticleContactReferenceCountLaunch (new in 5.12): (PxgSoftBody*,
// PxgParticleSystem*, PxgDeformablePairInfo*, PxgParticleDbContactBlock*, PxU32* numContacts,
// const PxReal dt, bool isVelocityIteration) -> dt @40, bool @44 -> 48-byte blob.
static const uint8_t kSbPsQuery[] = { 8, 8, 8, 8, 8, 4, 1 };
// sb_solveOutputSPDeltaVLaunch (5.12): (softbodies, particlesystems, contactInfos,
// contactBlocks, numContacts, float2* appliedForces, PxReal dt,
// PxsDeformableVolumeMaterialData* materials, bool isVelocityIteration) -> dt @48,
// materials @56, bool @64 -> 72 bytes.  sb_solveOutputParticleDeltaVLaunch (5.12) has
// float4* deltaP before appliedForces -> dt @56, materials @64, bool @72 -> 80 bytes.
static const uint8_t kSbPsSolveSb[] = { 8, 8, 8, 8, 8, 8, 4, 8, 1 };
static const uint8_t kSbPsSolvePs[] = { 8, 8, 8, 8, 8, 8, 8, 4, 8, 1 };
// P9.30: the contact gen it feeds.  5.12: twelve arguments (restDistances is gone), the
// last of them PxgParticleDbContactWriter by value (72 B, paramAlign 8): PxReal @0, six
// pointers @8..@48, PxU32 stackSizeBytes @56, three pointers @64..@80, the writer @88
// -> 160-byte blob.
static const uint8_t kClothPsCg[] = { 4, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 72 };
// P9.31 / 5.12: the consumer kernels of the same chain, four DIFFERENT packs, not aliased.
// cloth_particleContactPrepareLaunch(clothes, particlesystems, contacts, normalPens,
// barycentrics, PxgDeformablePairInfo*, numContacts, PxgParticleDbContactBlock*,
// float2* clothAppliedForces, float2* particleAppliedForces): ten pointers, 80 bytes.
static const uint8_t kClothPsPrepare[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };
// cloth_queryCPContactReferenceCountLaunch (new in 5.12): (clothes, particlesystems,
// contactInfos, contactBlocks, numContacts, const PxReal dt, bool isVelocityIteration) ->
// dt @40, bool @44 -> 48 bytes (the softbody twin's pack, kept as its own row).
static const uint8_t kClothPsQuery[] = { 8, 8, 8, 8, 8, 4, 1 };
// cloth_solveCPOutputClothDeltaVLaunch (5.12): (clothes, particlesystems, contactInfos,
// contactBlocks, numContacts, float2* appliedForces, PxsDeformableSurfaceMaterialData*
// materials, const PxReal dt, bool isVelocityIteration) -> dt @56, bool @60 -> 64 bytes.
// NOT the softbody pack: the cloth puts materials BEFORE dt.  The particle-side solve
// inserts float4* deltaP before appliedForces -> dt @64, bool @68 -> 72 bytes.
static const uint8_t kClothPsSolveCloth[] = { 8, 8, 8, 8, 8, 8, 8, 4, 1 };
static const uint8_t kClothPsSolveParticle[] = { 8, 8, 8, 8, 8, 8, 8, 8, 4, 1 };

// gpunarrowphase cloth-VERTEX-vs-COOKED-TRIANGLE-MESH contact gen (P9.26):
//   cloth_meshVertexContactGenLaunch(PxReal tolerenceLength, cmInputs*, transformCache*,
//   contactDistance*, restDistance*, gpuShapes*, femClothes*, shapeToRigidRemapTable*,
//   PxU32 stackSizeBytes, stackPtr*, midphasePairsNum*, stackSizeNeededOnDevice*,
//   PxgRigidDbContactWriter writer) -- launch site PxgNarrowphaseCore.cpp.  In 5.6.1 the
//   triangle sibling (kClothMeshContactGen) carried a filter pair buffer and its count that
//   this one did not; 5.12 removed them, and the two packs now coincide.
//   4 @0, seven pointers @8..@56, PxU32 @64, three pointers @72/@80/@88, then the 80-byte
//   writer by value.  Its paramAlign is 16 (P9.15e), and @96 is already 16-aligned, so
//   nothing moves -- recorded because the next by-value tail will have to check it again.
//   -> 176-byte blob, over Vulkan's guaranteed 128 and inside llvmpipe's 256.
static const uint8_t kClothMeshVertContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 80 };

// gpunarrowphase cloth-vs-HEIGHTFIELD midphase, BOTH kernels (P9.27):
//   cloth_heightfieldMidphaseGeneratePairsLaunch(PxU32 numNPWorkItems,
//   PxReal toleranceLength, cmInputs*, transformCache*, contactDistance*, gpuShapes*,
//   clothes*, stackPtr*, midphasePairsNum*, PxU32 stackSizeBytes) -- launch site
//   PxgNarrowphaseCore.cpp:6909, and cloth_midphaseVertexHeightfieldLaunch at :7060
//   with the SAME ten arguments in the same order.  Two 4-byte scalars @0/@4, seven
//   pointers @8..@56, PxU32 @64 -> 72-byte blob.
//
//   ONE row for both names, and here that is not a claim about two bodies being alike:
//   the CUDA declares ONE __device__ clothHeightfieldMidphaseCore and calls it from
//   both kernels, so the argument packs are the same pack by construction.
//
//   NOT kSbHfMidphase { 4,4,8,8,8,8,8,4,8,8 }, though both are 72 bytes over the same
//   ten types: there stackSizeBytes sits at @48 BEFORE the two output pointers, here it
//   sits at @64 AFTER them.  Reading one with the other's layout hands the kernel a
//   byte count where a device pointer belongs.
static const uint8_t kClothHfMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 4 };

// gpunarrowphase cloth-vs-HEIGHTFIELD contact gen, the LIVE one (P9.27b):
//   cloth_heightfieldContactGenLaunch(PxReal tolerenceLength, cmInputs*, transformCache*,
//   contactDistance*, restDistance*, gpuShapes*, clothes*, shapeToRigidRemapTable*,
//   stackPtr*, midphasePairsNum*, PxU32 stackSizeBytes, stackSizeNeededOnDevice*,
//   PxgRigidDbContactWriter writer) -- launch site PxgNarrowphaseCore.cpp (5.12: unchanged
//   shape; the writer type changed, at the same 80 bytes).
//   4 @0, nine pointers @8..@72, PxU32 @80, a pointer @88, then the 80-byte writer at
//   @96 (already 16-aligned, so paramAlign moves nothing) -> 176-byte blob.
//
//   NOT kClothMeshContactGen, though both end in a writer and both are 176 bytes: there
//   stackSizeBytes sits at @64 BEFORE the two stack pointers.
static const uint8_t kClothHfContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 80 };

// gpunarrowphase cloth-VERTEX-vs-HEIGHTFIELD contact gen, the DISABLED one (P9.27b):
//   cloth_heightfieldVertexContactGenLaunch(... the SAME thirteen arguments as above,
//   in a DIFFERENT ORDER: the writer comes BEFORE stackSizeBytes and
//   stackSizeNeededOnDevice) -- launch site PxgNarrowphaseCore.cpp:7157.
//   4 @0, nine pointers @8..@72, the 80-byte writer at @80, PxU32 @160, a pointer @168
//   -> 176-byte blob.
//
//   BOTH ARE 176 BYTES AND THE LAYOUTS DIFFER.  That is the sharpest instance in this
//   file of the hazard these rows exist for: reading one with the other's layout hands
//   the kernel a byte count where a device pointer belongs, and the sizes match so
//   nothing else would catch it.  Two names, two rows, deliberately adjacent so the
//   difference is read rather than diffed.
static const uint8_t kClothHfVertContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 80, 4, 8 };

// gpusimulationcontroller FEM-vs-FEM ATTACHMENT pair (P8.19), PhysX 5.12:
//   femAttachmentPrepareLaunch(PxgDeformableAttachment* femAttachments,
//   PxU32* activeFemAttachments, PxU32 numFemAttachments, PxgDbDbAttachmentBlock* attachmentBlocks)
//   -- launched by both the softbody and the cloth core.  8 @0, 8 @8, PxU32 @16, then a
//   pointer realigned to @24 -> 32-byte blob.
static const uint8_t kFemAttachPrep[] = { 8, 8, 4, 8 };
//   cloth_solveOutputAttachmentClothClothDeltaVLaunch(PxgFEMCloth* clothes,
//   PxgDbDbAttachmentBlock* attachmentBlocks, const PxU32 numAttachments, const PxReal dt,
//   const bool isVelocityIteration) -- PhysX 5.12 (the 5.6.1 kFemAttachSolve {8,8,4} row is
//   gone).  PxU32 @16, PxReal @20, bool @24 -> 32 bytes.
static const uint8_t kClothClothAttachSolve[] = { 8, 8, 4, 4, 1 };
//   cloth_queryClothClothAttachmentReferenceCountLaunch(PxgFEMCloth* clothes,
//   PxgDbDbAttachmentBlock* attachmentBlocks, const PxU32 numAttachments) (new in 5.12)
//   -> PxU32 @16 -> 24 bytes.
static const uint8_t kClothClothAttachQuery[] = { 8, 8, 4 };
//   sb_solveOutputSoftBodyAttachmentDeltaVLaunch(PxgSoftBody* softbodies,
//   PxgDbDbAttachmentBlock* attachmentBlocks, const PxU32 numAttachments, const PxReal dt,
//   const bool isVelocityIteration) -- PhysX 5.12.  PxU32 @16, PxReal @20, bool @24 -> 32 bytes.
static const uint8_t kSbFemAttachSolve[] = { 8, 8, 4, 4, 1 };
//   sb_queryClothAttachmentReferenceCountLaunch(PxgSoftBody*, PxgFEMCloth*,
//   PxgDbDbAttachmentBlock*, const PxU32 numAttachments) (new in 5.12) -> PxU32 @24 -> 32 bytes.
static const uint8_t kSbClothAttachQuery[] = { 8, 8, 8, 4 };
//   sb_solveOutputClothAttachmentDeltaVLaunch(PxgSoftBody* softbodies, PxgFEMCloth* clothes,
//   PxgDbDbAttachmentBlock* attachmentBlocks, PxU32 numAttachments, const PxReal dt,
//   const bool isVelocityIteration) -- PhysX 5.12.  PxU32 @24, PxReal @28, bool @32 -> 40
//   bytes.  It canNOT share a two-pointer row: `clothes` occupies the slot the softbody row
//   keeps `attachmentBlocks` in, so reusing it yields a plausible pointer rather than a fault.
static const uint8_t kClothSbAttachSolve[] = { 8, 8, 8, 4, 4, 1 };

// gpunarrowphase softbody-vs-CLOTH midphase (P8.8):
//   sb_clothMidphaseGeneratePairsLaunch(PxReal toleranceLength, cmInputs*, transformCache*,
//   bounds*, contactDistance*, gpuShapes*, softbodies*, clothes*, PxU32 stackSizeBytes,
//   stackPtr*, midphasePairsNum*) -> 4 @0, seven pointers @8..@56, PxU32 @64, then a pointer
//   realigned to @72 and @80 -> 88-byte blob.  The launch is 2D in the GRID
//   (x = SB_SBMIDPHASE = 1024, y = numTests); the bridge forwards both.
static const uint8_t kSbClothMidphase[] = { 4, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8 };

// sb_clothContactGenLaunch(PxReal tolerenceLength, cmInputs*, transformCache*,
//   contactDistance*, gpuShapes*, softbodies*, clothes*, stackPtr*, midphasePairsNum*,
//   PxU32 stackSizeBytes, stackSizeNeededOnDevice*, PxgDbDbContactWriter writer) (5.12: the
//   filter pair arguments are gone) -> 4 @0, eight pointers @8..@64, PxU32 @72, a pointer
//   realigned to @80, then the 56-byte writer at @88 -> 144-byte blob.
static const uint8_t kSbClothContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 56 };

// sb_clothVertMidphaseGeneratePairsLaunch(PxReal toleranceLength, cmInputs*, transformCache*,
//   bounds*, contactDistance*, gpuShapes*, softbodies*, clothes*, PxU32 stackSizeBytes,
//   PxReal nbCollisionPairUpdatesPerTimestep, stackPtr*, midphasePairsNum*) -> 4 @0, seven
//   pointers @8..@56, PxU32 @64, PxReal @68, then a pointer realigned to @72 and @80 ->
//   88-byte blob.  SAME SIZE as kSbClothMidphase but NOT the same layout: there @68 is dead
//   padding before a pointer, here it carries a real PxReal.
static const uint8_t kSbClothVertMidphase[] = { 4, 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8 };

// sb_clothVertContactGenLaunch(PxReal tolerenceLength, cmInputs*, transformCache*,
//   contactDistance*, gpuShapes*, softbodies*, clothes*, PxU32 stackSizeBytes, stackPtr*,
//   midphasePairsNum*, stackSizeNeededOnDevice*, PxgDbDbContactWriter writer) (5.12) ->
//   4 @0, six pointers @8..@48, PxU32 @56, pointers @64/@72/@80, the 56-byte writer at @88
//   -> 144-byte blob.  SAME SIZE and SAME argument count as kSbClothContactGen, but
//   stackSizeBytes sits BEFORE the stack pointer here and after midphasePairsNum there.
static const uint8_t kSbClothVertContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 56 };

// sb_clothContactPrepareLaunch(softbodies*, clothes*, normalPens*, barycentrics0*,
//   barycentrics1*, contactInfos*, numContacts*, contactBlocks*, float2* appliedForces,
//   PxU32 maxContacts) -- PhysX 5.12 (the material pointers are gone) -> nine pointers
//   @0..@64, PxU32 @72 -> 80-byte blob.
static const uint8_t kSbClothContactPrepare[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 4 };

// sb_querySCContactReferenceCountLaunch(softbodies*, clothes*, contactInfos*, barycentrics0*,
//   barycentrics1*, contactBlocks*, numContacts*, PxReal dt, bool isVelocityIteration)
//   (new in 5.12) -> seven pointers, dt @56, bool @60 -> 64-byte blob.
static const uint8_t kSbClothQuery[] = { 8, 8, 8, 8, 8, 8, 8, 4, 1 };

// sb_solveOutputSCDeltaVLaunch(softbodies*, clothes*, contactInfos*, barycentrics0*,
//   barycentrics1*, contactBlocks*, numContacts*, PxReal dt, float2* appliedForces,
//   sbMaterials*, clothMaterials*, bool isVelocityIteration) -- PhysX 5.12 -> seven pointers,
//   dt @56, pointers @64/@72/@80, bool @88 -> 96-byte blob.
static const uint8_t kSbClothSolve[] = { 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 1 };

// gpunarrowphase / gpusimulationcontroller softbody SELF-collision SOLVE chain (P8.4
// tranche b):
//   sb_fem_contact_remap_to_simLaunch(const PxgSoftBody* softbodies, const float4* point,
//     float4* outBarycentric0, float4* outBarycentric1, PxgDeformablePairInfo* outContactInfo,
//     PxU32* totalContactCount, PxU32* prevContactCount, const PxU32 maxNbContacts)  -- 5.12
//   (the `point` stream is new).  Seven device pointers @0..48 and a PxU32 @56 -> 64-byte
//   blob.  The launch is 2D in the GRID: gridDim.y == 2 for a volume-volume pair (row 1
//   remaps side 0 by lookup, row 0 side 1 by search), 1 for cloth-vs-softbody.
static const uint8_t kSbFemContactRemapToSim[] = { 8, 8, 8, 8, 8, 8, 8, 4 };
//   sb_softbodyContactPrepareLaunch(PxgSoftBody*, float4* contacts, float4* normalPens,
//     float4* barycentrics0, float4* barycentrics1, PxgDeformablePairInfo* contactInfos,
//     PxU32* numContacts, PxgDbDbContactBlock* contactBlocks,
//     float2* softBodyAppliedForces, const PxU32 maxContacts)  -- PhysX 5.12.  Nine device
//   pointers @0..64 and a PxU32 @72 -> 80-byte blob.
static const uint8_t kSbSsContactPrepare[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 4 };
//   sb_querySSContactReferenceCountLaunch(PxgSoftBody*, PxgDeformablePairInfo* contactInfos,
//     const float4* barycentrics0, const float4* barycentrics1, PxgDbDbContactBlock*,
//     PxU32* numContacts, const PxReal dt, bool isVelocityIteration)  (new in 5.12) -> six
//   pointers, dt @48, bool @52 -> 56-byte blob.
static const uint8_t kSbSsQuery[] = { 8, 8, 8, 8, 8, 8, 4, 1 };
//   sb_solveOutputSSDeltaVLaunch(PxgSoftBody*, PxgDeformablePairInfo* contactInfos,
//     const float4* barycentrics0, const float4* barycentrics1, PxgDbDbContactBlock*,
//     PxU32* numContacts, const PxReal dt, float2* appliedForces,
//     PxsDeformableVolumeMaterialData* materials, bool isVelocityIteration)  -- PhysX 5.12,
//   one kernel for PGS and TGS.  Six pointers, dt @48, pointers @56/@64, bool @72 -> 80 bytes.
static const uint8_t kSbSolveOutputSSDeltaV[] = { 8, 8, 8, 8, 8, 8, 4, 8, 8, 1 };

// gpusimulationcontroller softbody CO-ROTATED STRESS FIELD (P8.5):
//   sb_calculateStressLaunch(PxgSoftBody* gSoftbodies, const PxU32* activeSoftbodies,
//     PxsDeformableVolumeMaterialData* matData)  -- launch site PxgSoftBodyCore.cpp:2996.
//   Three device pointers -> 24-byte blob.  The launch is 2D in the GRID
//   (x = ceil(maxTetrahedrons / 256), y = the active softbodies); the bridge forwards both.
static const uint8_t kSbCalculateStress[] = { 8, 8, 8 };

// gpusimulationcontroller softbody-vs-rigid CONSTRAINT PREPARE, PhysX 5.12:
//   sb_rigidContactPrepareLaunch(PxgSoftBody* softbodies, float4* contacts_restW,
//     float4* normalPens, float4* barycentrics, PxgDeformablePairInfo* contactInfos,
//     PxU32* numContacts, PxgRigidDbContactBlock* contactBlocks, PxgPrePrepDesc* preDesc,
//     PxgConstraintPrepareDesc* prepareDesc, float2* rigidAppliedForces, PxReal invDt,
//     PxgSolverSharedDescBase* sharedDesc, bool isTGS).  Ten device pointers + PxReal (@80)
//   + device pointer (@88) + bool (@96) -> natural-alignment blob = 104 bytes.  Kept as its
//   own row rather than aliased onto the cloth prepare's.
static const uint8_t kSbRigidContactPrep[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 1 };
// gpusimulationcontroller softbody-vs-rigid COLLISION SOLVE, PhysX 5.12 (one kernel each for
// PGS and TGS; the velocity reader takes solverBodyVelPool instead of the shared desc):
//   sb_queryRigidSoftContactReferenceCountLaunch(PxgSoftBody*, PxgDeformablePairInfo*,
//     const float4* barycentrics, PxgRigidDbContactBlock*, PxU32* numContacts,
//     PxgPrePrepDesc*, PxgSolverCoreDesc*, PxgArticulationCoreDesc*, float4* solverBodyVelPool,
//     const PxReal dt, float2* appliedForces, PxU32* rigidBodyRefCounts, bool isTGS,
//     bool isVelocityIteration) -> nine pointers, dt @72, pointers @80/@88, bools @96/@97
//   -> 104 bytes.
static const uint8_t kSbRigidContactQuery[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 1, 1 };
//   sb_solveRigidSoftCollisionLaunch(PxgSoftBody*, PxgDeformablePairInfo*,
//     const PxU16* contactRigidMaterials, const float4* barycentrics, PxgRigidDbContactBlock*,
//     PxU32* numContacts, PxgPrePrepDesc*, PxgSolverCoreDesc*, PxgArticulationCoreDesc*,
//     float4* solverBodyVelPool, float4* rigidDeltaVel, float2* appliedForces,
//     PxU32* rigidBodyRefCounts, const PxReal dt, PxsDeformableVolumeMaterialData* materials,
//     const PxsMaterialData* rigidBodyMaterials, bool isTGS, bool isVelocityIteration)
//   -> thirteen pointers, dt @104, pointers @112/@120, bools @128/@129 -> 136 bytes.
static const uint8_t kSbRigidContactSolve[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 1, 1 };

// gpusimulationcontroller particlesystem.cu (P6.2 PBD grid build + reorder):
//   ps_calculateHashLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems) — grid-cell hash + identity seed.
//   Launch site PxgParticleSystemCore.cpp:636 packs two device pointers
//   { particleSystemsd, activeParticleSystemsd } -> 16-byte blob.
static const uint8_t kPsCalcHash[] = { 8, 8 };
// P9.13c: ps_diffuseParticleCopy / ps_diffuseParticleSum -- the same two pointers
// plus a PxU32 count that neither body reads.
static const uint8_t kPsDiffCount[] = { 8, 8, 4 };
// P9.13d: ps_diffuseParticleCreate(particleSystems, activeParticleSystems,
// randomTable, randomTableSize, dt) -- diffuseParticles.cu:386.
static const uint8_t kPsDiffCreate[] = { 8, 8, 8, 4, 4 };
//   ps_reorderDataAndFindCellStartLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32 id) — gather + cell start/end.  Launch site
//   PxgParticleSystemCore.cpp:681 packs { particleSystemsd, id } (pointer +
//   PxU32 by value) -> {8,4} = 12, rounded to the 8-alignment -> 16-byte blob.
static const uint8_t kPsReorder[] = { 8, 4 };

// gpusimulationcontroller particlesystem.cu (P6.3 PBD self-collision + solve):
//   ps_selfCollisionLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32 id) — 3x3x3 grid neighbour search.  Launch site
//   PxgParticleSystemCore.cpp:1043 packs { particleSystemsd, id } (pointer +
//   PxU32 by value) -> {8,4}; reuses kPsReorder (identical shape).
//   ps_solveOneWayContactDeltaVLaunch(PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, PxReal invDt, PxReal dt,
//     bool isVelocityIteration) — one-way contact solve.  PhysX 5.12 dropped the
//   PxReal biasCoefficient (5.6.1: {8,8,4,4,4,1}).  Launch site
//   PxgParticleSystemCore.cpp solveOneWayCollision -> {8,8,4,4,1} = 25 data bytes,
//   rounded to the 8-align -> 32-byte blob (bool at @24).
static const uint8_t kPsSolveOneWay[] = { 8, 8, 4, 4, 1 };
//   ps_applyDeltaLaunch(PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, PxReal dt) — SOR-average mDelta into
//   mAccumDeltaP.  Launch site PxgParticleSystemCore.cpp:1526 -> {8,8,4};
//   reuses kPsUpdateUserBuffer (identical shape).
//   ps_updateParticleLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, PxReal invDt,
//     bool isVelocityIteration) — apply accumDeltaP + recompute velocity (5.12
//     renamed skipNewPositionAdjustment; same pack).
//   Launch site PxgParticleSystemCore.cpp:1568 -> {8,8,4,1} = 24-byte blob
//   (bool at @20).
static const uint8_t kPsUpdateParticle[] = { 8, 8, 4, 1 };

// gpusimulationcontroller particlesystem.cu (P6.4a-1 PBD bound bookkeeping):
//   ps_updateBoundFirstPassLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32 id, const bool isTGS, PxBounds3* bounds) — per-block world AABB
//   reduce.  Launch site PxgParticleSystemCore.cpp:856 packs
//   { particleSystems, particleSystemId, isTGS, tempBuf } (ptr + PxU32 + bool +
//   ptr) -> {8,4,1,8} = 24-byte blob (bool @12, bounds @16).
static const uint8_t kPsUpdateBound1[] = { 8, 4, 1, 8 };
//   ps_updateBoundSecondPassLaunch(PxgParticleSystem* particleSystems,
//     const PxU32 id, const PxBounds3* bounds, const PxU32 numBounds,
//     PxBounds3* boundArray, const PxReal* contactDists, const PxU32 elemIndex)
//   — global AABB + fatten + centre.  Launch site
//   PxgParticleSystemCore.cpp:907 packs { particleSystems, particleSystemId,
//   tempBuf, numBlocks, boundArray, contactDists, elemId }
//   -> {8,4,8,4,8,8,4} = 56-byte blob.
static const uint8_t kPsUpdateBound2[] = { 8, 4, 8, 4, 8, 8, 4 };

// gpunarrowphase cudaParticleSystem.cu (P6.4a-1 PBD primitive cell-range):
//   ps_primitivesBoundFirstPassLaunch(const PxU32 numTests,
//     const PxgContactManagerInput* cmInputs, const PxgShape* shapes,
//     const PxsCachedTransform* transformCache, const PxBounds3* bounds,
//     const PxReal* contactDistance, const PxgParticleSystem* particleSystems,
//     PxU32* blockOffsets, PxU32* offsets) — per-pair cell-range count + scan.
//   Launch site PxgNarrowphaseCore.cpp:3151 -> {4,8,8,8,8,8,8,8,8} = 72-byte blob.
static const uint8_t kPsPrimBound1[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8 };
//   ps_primitivesBoundSecondPassLaunch(const PxU32 numTests,
//     const PxU32* blockOffsets, PxU32* offsets, PxU32* totalNumPairs) —
//   block-total scan + fold.  Launch site PxgNarrowphaseCore.cpp:3190
//   -> {4,8,8,8} = 32-byte blob.
static const uint8_t kPsPrimBound2[] = { 4, 8, 8, 8 };

// gpunarrowphase cudaParticleSystem.cu:1189 (P6.4a-2 particle contact generator):
//   ps_primitivesCollisionLaunch(const bool isTGS, const PxU32 numTests,
//     const PxReal toleranceLength, const PxgContactManagerInput* cmInputs,
//     PxgShape* shapes, const PxsCachedTransform* transformCache,
//     const PxBounds3* bounds, const PxReal* contactDistance,
//     const PxReal* restDistances, const PxsMaterialData* materials,
//     const PxU32* startIndices, const PxU32* totalNumPairs,
//     PxgParticleSystem* particleSystems, const PxNodeIndex* shapeToRigidRemapTable,
//     PxgRigidParticleContactWriter writer) — PhysX 5.12: the writer is passed BY
//   VALUE (9 device pointers + PxU32 maxContacts + 4B tail pad = 80 bytes,
//   sizeof(PxgRigidParticleContactWriter), PxgParticleSystem.h).
//   Blob: bool @0, u32 @4, f32 @8, first ptr @16, paramAlign(80) = 16 puts the
//   writer at @112 -> {1,4,4,8x11,80} = 192-byte blob.
static const uint8_t kPsPrimCollide[] = { 1, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpunarrowphase cudaParticleSystem.cu:1324 (P9.13g) -- the DIFFUSE twin of the
// row above.  Identical 14-argument head and NO writer: the diffuse path writes
// per-particle one-way arrays reached through the particle system itself, not a
// global contact list, so there is nothing to pass by value.
//   -> {1,4,4,8x11} = 104-byte blob, i.e. exactly kPsPrimCollide's head.
//   Launch site PxgNarrowphaseCore.cpp:3300, grid (1024,1,1) block (256,1,1).
static const uint8_t kPsPrimDiffuseCollide[] = { 1, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };

// gpunarrowphase cudaParticleSystem.cu (P9.14b, PhysX 5.12) -- the particle-vs-CONVEX
// contact generator.  The kPsPrimCollide head, then the contact outputs as SEPARATE
// arguments rather than a writer: PxgDeformablePairInfo* particleContactInfos,
// float4* particleContactNormalPens (the 5.12 SoA split of 5.6.1's one
// PxgParticlePrimitiveContact*), numParticleContacts, the six sort arrays and
// maxContacts.  Pointers at 104..168, the u32 at 176.
//   -> {1,4,4,8x20,4} = 184-byte blob (psContactGenBda's PsConvexParams).
static const uint8_t kPsConvexCollide[] = { 1, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
                                            8, 8, 8, 8, 8, 8, 8, 8, 8, 4 };

// gpunarrowphase particleSystemMeshMidphase.cu:775 (P9.10) — the particle-vs-
// TRIANGLE-MESH midphase and contact generation:
//   ps_meshCollisonLaunch(const bool isTGS, const PxReal tolerenceLength,
//     const PxgContactManagerInput*, const PxsCachedTransform*,
//     const PxReal* contactDistance, const PxReal* restDistances,
//     const PxgShape*, PxgParticleSystem*, const PxNodeIndex* shapeToRigidRemapTable,
//     PxgParticleContactWriter writer)
//   Same by-value 72-byte writer tail as kPsPrimCollide, but a SHORTER head: this
//   kernel takes neither the bounds/materials/startIndices block nor a pair count,
//   because its pair index is blockIdx.y rather than a flattened work index.
//   Natural-alignment blob: bool @0, PxReal @4, seven pointers @8..@56, writer @64
//   -> {1,4,8x7,72} = 136 bytes.
//   NOTE `tolerenceLength` is in the signature and NEVER READ by this kernel body
//   (the SDF twin reads it).  It stays in the row because dropping it would shift
//   every later offset by four bytes.
//   Launch site PxgNarrowphaseCore.cpp:3966: grid (PS_MESH_COLLISION = 16384,
//   numTests, 2) x block (WARP_SIZE, PS_MIDPHASE_COLLISION_WAPRS_PER_BLOCK = 1, 1).
//   PhysX 5.12: the writer is PxgRigidParticleContactWriter (80 bytes, SoA pair info +
//   normalPen); paramAlign(80) = 16 keeps it at @64 -> {1,4,8x7,80} = 144 bytes.
static const uint8_t kPsMeshCollide[] = { 1, 4, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpunarrowphase particleSystemHFMidPhaseCG.cu:262 (P9.11 particle-vs-HEIGHTFIELD
// midphase + contact gen):
//   ps_heightfieldCollisonLaunch(const bool isTGS, const PxReal toleranceLength,
//     const PxgContactManagerInput*, const PxsCachedTransform*, const PxReal*
//     contactDistance, const PxReal* restDistances, const PxgShape*,
//     PxgParticleSystem*, PxNodeIndex* shapeToRigidRemapTable,
//     PxgParticleContactWriter writer)
//   The argument list is BYTE-IDENTICAL to kPsMeshCollide's -- same head, same
//   by-value writer tail, same 136-byte blob -- and `toleranceLength` is unread here
//   too.  It gets its own symbol anyway, on the kRadixDescPlain/kRadixDescNoCount
//   precedent: a later divergence in either kernel must not be able to corrupt the
//   other through a shared row.
//   Launch site PxgNarrowphaseCore.cpp:4065: grid (PS_HEIGHTFIELD_COLLISION = 4096,
//   numTests, 2) x block (PS_HEIGHTFIELD_COLLISION = 64, 1, 1) -- 64 threads, NOT a
//   warp shape, unlike the mesh twin.
//   PhysX 5.12: the 80-byte PxgRigidParticleContactWriter at @64 -> 144 bytes.
static const uint8_t kPsHfCollide[] = { 1, 4, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpunarrowphase/src/CUDA/particleSystemMeshMidphase.cu:746 (P9.12h, the SDF
// particle midphase + contact gen):
//   ps_sdfMeshCollisonLaunch(const PxReal tolerenceLength,
//     const PxgContactManagerInput*, const PxsCachedTransform*, const PxReal*
//     contactDistance, const PxReal* restDistances, const PxgShape*,
//     PxgParticleSystem*, PxNodeIndex* shapeToRigidRemapTable,
//     PxgParticleContactWriter writer)
//   The two siblings above start with a `bool isTGS`; THIS ONE DOES NOT.  Its
//   list is otherwise theirs -- the dead PxReal, the same seven pointers and the
//   same 72-byte by-value writer -- so the blob is 136 bytes there and 132 (padded
//   to 136) here, with every field one slot earlier.  Reusing kPsHfCollide would
//   shift every pointer by four bytes and hand the kernel a wild address.
//   Launch site PxgNarrowphaseCore.cpp:3903: grid (numTests, 2, 1) x block
//   (1024, 1, 1).  Note the grid shape is ALSO different from the two siblings',
//   which put the pair on Y and the diffuse pass on Z; here the pair is on X.
//   PhysX 5.12: the 80-byte PxgRigidParticleContactWriter at @64 -> 144 bytes.
static const uint8_t kPsSdfCollide[] = { 4, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpunarrowphase/src/CUDA/femClothPrimitives.cu:2310 (P9.34c, the SDF CLOTH contact gen):
//   cloth_sdfMeshContactGenLaunch(const PxU32 numWorkItems, const PxgContactManagerInput*,
//     const PxsCachedTransform*, const PxReal* contactDistances, const PxReal* restDistances,
//     const PxgShape*, const PxgFEMCloth*, const PxNodeIndex* shapeToRigidRemapTable,
//     PxgRigidDbContactWriter writer)   (5.12: the filter pair arguments are gone)
//   The particle sibling above is the closest relative: it leads with a PxReal the kernel
//   never reads where this one leads with a real PxU32 count, and its by-value writer is PxgRigidParticleContactWriter where this one's is
//   PxgRigidDbContactWriter.  In 5.12 both writers are 80 bytes and both land at @64, so the
//   two rows are byte-identical; they stay separate rows, like the other twins.
//   Launch site PxgNarrowphaseCore.cpp:6507: grid (numTests, 1, 1) x block (1024, 1, 1) --
//   ONE BLOCK per test, whatever the "each warp deal with one test" comment above it says.
static const uint8_t kClothSdfContactGen[] = { 4, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpunarrowphase/src/CUDA/softbodySoftbodyMidPhase.cu:1121 (P9.35c, the SDF
// SOFTBODY midphase):
//   sb_sdfMeshMidphaseGeneratePairsLaunch(const PxReal tolerenceLength,
//     const PxgContactManagerInput*, const PxsCachedTransform*, const PxBounds3*,
//     const PxReal* contactDistance, const PxReal* restDistance, const PxgShape*,
//     const PxgSoftBody*, const PxNodeIndex* shapeToRigidRemapTable,
//     PxgRigidDbContactWriter writer)   (5.12: the filter pair arguments are gone)
//   The cloth sibling above is the nearest relative and cannot share a row: this
//   one LEADS with a PxReal the kernel never reads where that one leads with a
//   real PxU32 count, and it carries an extra `bounds` pointer -- also never read
//   -- which shifts every later argument by eight bytes.  Two dead parameters, and
//   both of them still occupy their slots.
//   Launch site PxgNarrowphaseCore.cpp:4886: grid (numTests, 1, 1) x block
//   (1024, 1, 1) -- one block per test, and no count argument to guard against.
//   P9.97b / 5.12: blob 160 bytes, the writer at @80 -- paramAlign(80) = 16 after the
//   eight pointers end at @72.  (5.6.1: 176 bytes, the writer at @96 after nbFilterPairs.)
static const uint8_t kSbSdfMidphase[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 80 };

// gpucommon/src/CUDA/radixSortImpl.cu (P6.2 grid radix sort):
//   radixSortMultiBlockLaunchWithoutCount(PxgRadixSortDesc* desc, PxU32 startBit)
//   / radixSortMultiCalculateRanksLaunchWithoutCount(same ABI) — the numKeys
//   push param the WithCount twins carry is dropped (sourced from desc.count),
//   leaving a device pointer + PxU32 -> {8,4} = 16-byte blob.
static const uint8_t kRadixDescNoCount[] = { 8, 4 };

// gpucommon/src/CUDA/radixSortImpl.cu:39 / :53 (P6.4b-1 plain radix twins the PBD
// particle contact-sort loop drives, PxgParticleSystemCore.cpp:1141):
//   radixSortMultiBlockLaunch(PxgRadixSortBlockDesc* desc, const PxU32 gStartBit)
//   / radixSortMultiCalculateRanksLaunch(same ABI) — SAME {desc, startBit} = {8,4}
//   push pack as the WithoutCount twins; the numKeys difference (deref'd from the
//   PxgRadixSortBlockDesc::numKeys DEVICE POINTER @48, not the inline count) is
//   entirely on-device, so this row is shared.  Launched grid (RADIX_SORT, 2, 1).
static const uint8_t kRadixDescPlain[] = { 8, 4 };

// gpunarrowphase cudaParticleSystem.cu (P6.4b-1 contact reorder, PhysX 5.12):
//   ps_reorderPrimitiveContactsLaunch(const PxgDeformablePairInfo* particleContactInfos,
//     const float4* particleContactNormalPens, const PxI32* numParticleContacts,
//     const PxU32* remapByRigid, const PxU32* remapByParticle,
//     PxgDeformablePairInfo* sortedContactInfosByRigid, float4* sortedContactNormalPensByRigid,
//     PxgDeformablePairInfo* sortedContactInfosByParticle, float4* sortedContactNormalPensByParticle)
//   -> 9 device pointers = 72-byte blob (the SoA split of 5.6.1's six-pointer row).
static const uint8_t kPsReorderContacts[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller particlesystem.cu (P6.4b-1 range-find pass 1, PhysX 5.12):
//   ps_findStartEndParticleFirstLaunch(PxgParticleSystem* particleSystems,
//     PxgDeformablePairInfo* sortedContactInfos, PxU32* numContacts,
//     PxU32* blockOffsets, PxU32* offsets)
//   -> 5 device pointers = {8,8,8,8,8} = 40-byte blob (particleSystems ABI-only,
//   never dereferenced).  Launch PxgParticleSystemCore.cpp:1648.
static const uint8_t kPsFindStartEnd1[] = { 8, 8, 8, 8, 8 };

// gpusimulationcontroller particlesystem.cu (P6.4b-1 range-find pass 2, PhysX 5.12):
//   ps_findStartEndParticleSecondLaunch(PxgDeformablePairInfo* sortedContactInfos,
//     PxU32* numContacts, PxU32* blockOffsets, PxU32* offsets, PxU32* totalNumPairs,
//     PxU32* rangeStart, PxU32* rangeEnd)
//   -> 7 device pointers = {8,8,8,8,8,8,8} = 56-byte blob.  Launch PxgParticleSystemCore.cpp:1690.
static const uint8_t kPsFindStartEnd2[] = { 8, 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller particlesystem.cu (P6.4b-2 contact constraint prep, PhysX 5.12):
//   ps_contactPrepareLaunch(PxgParticleSystem* particleSystems,
//     PxgDeformablePairInfo* sortedContactInfos, const float4* sortedContactNormalPens,
//     PxU32* numContacts, PxgRigidParticleContactBlock* contactBlocks,
//     PxgPrePrepDesc* preDesc, PxgConstraintPrepareDesc* prepareDesc,
//     float2* appliedForces, PxReal dt, bool isTGS, float4* deltaVel,
//     PxgSolverSharedDescBase* sharedDesc)
//   -> {8,8,8,8,8,8,8,8,4,1,8,8} = 88-byte blob (dt@64, isTGS byte@68, deltaVel@72
//   after the 8-align).  Launches PxgParticleSystemCore.cpp prepPrimitiveConstraint
//   (by rigid, with deltaVel) and PxgPBDParticleSystemCore.cpp prepParticleConstraint
//   (by particle, deltaVel NULL).
static const uint8_t kPsContactPrepare[] = { 8, 8, 8, 8, 8, 8, 8, 8, 4, 1, 8, 8 };

// gpusimulationcontroller particlesystem.cu (NEW in PhysX 5.12, the PC mass-splitting
// pre-count):
//   ps_queryPCContactReferenceCountLaunch(PxgParticleSystem* particleSystems,
//     PxgDeformablePairInfo* sortedContactInfos, PxgRigidParticleContactBlock* contactBlocks,
//     PxU32* numContacts, PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
//     float4* solverBodyVelPool, PxU32* rigidRefCount, PxReal dt, bool isTGS,
//     PxgArticulationCoreDesc* artiCoreDesc)
//   -> {8,8,8,8,8,8,8,8,4,1,8} = 80-byte blob (dt@64, isTGS byte@68, artiCoreDesc@72).
//   Launch PxgParticleSystemCore.cpp solvePrimitiveCollisionForParticles.
static const uint8_t kPsQueryPCRefCount[] = { 8, 8, 8, 8, 8, 8, 8, 8, 4, 1, 8 };

// gpusimulationcontroller particlesystem.cu (P6.4b-2 particle-side PC solve, PhysX 5.12;
// the TGS twin is folded into isTGS):
//   ps_solvePCOutputParticleDeltaVLaunch(PxgParticleSystem* particleSystems,
//     PxgDeformablePairInfo* sortedContactInfos, PxgRigidParticleContactBlock* contactBlocks,
//     PxU32* numContacts, PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
//     float4* solverBodyVelPool, float4* deltaPos, float2* appliedForces,
//     PxU32* rigidRefCount, PxReal dt, bool isVelocityIteration, bool isTGS,
//     PxgArticulationCoreDesc* artiCoreDesc)
//   -> {8x10, 4, 1, 1, 8} = 96-byte blob (dt@80, isVelocityIteration byte@84, isTGS
//   byte@85, artiCoreDesc@88).  ps_solvePCOutputRigidDeltaVLaunch takes the identical
//   pack (deltaVel in the deltaPos slot).
static const uint8_t kPsSolvePCParticle[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 1, 1, 8 };

// gpusimulationcontroller particlesystem.cu (P6.4b-2 per-particle deltaV accum, PhysX 5.12):
//   ps_accumulateDeltaVParticleLaunch(PxgParticleSystem* particleSystems,
//     PxgDeformablePairInfo* sortedContactInfos, PxU32* totalNumPairs,
//     PxU32* rangeStart, PxU32* rangeEnd, float4* deltaPos)
//   -> 6 device pointers = {8,8,8,8,8,8} = 48-byte blob.
static const uint8_t kPsAccumulateDeltaVParticle[] = { 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller particlesystem.cu (P9.8, PhysX 5.12):
//   ps_accumulateRigidDensity(PxgParticleSystem* particleSystems,
//     PxgDeformablePairInfo* sortedContactInfos, const float4* sortedContactNormalPens,
//     PxU32* totalNumPairs, PxU32* rangeStart, PxU32* rangeEnd)
//   -> 6 device pointers = 48-byte blob (5.6.1: five, the kPsFindStartEnd1 shape).
//   Launch PxgPBDParticleSystemCore.cpp prepParticleConstraint.
static const uint8_t kPsAccumulateRigidDensity[] = { 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller particlesystem.cu (P9.48a: the FEM twins of the range-find
// passes and the accumulate -- the same algorithms keyed on PxgDeformablePairInfo::ref0
// instead of ref1 (PhysX 5.12), launched from BOTH PxgSoftBodyCore.cpp and
// PxgFEMClothCore.cpp).  Byte-for-byte the same rows as their particle twins:
//   ps_findStartEndFEMFirstLaunch  -> 5 pointers = 40 bytes  (PxgSoftBodyCore.cpp:2356,
//                                                             PxgFEMClothCore.cpp:426)
//   ps_findStartEndFEMSecondLaunch -> 7 pointers = 56 bytes  (:2416 / :456)
//   ps_accumulateFEMParticleDeltaVLaunch -> 6 pointers = 48  (:1545 / :2277)
static const uint8_t kPsFindStartEndFem1[] = { 8, 8, 8, 8, 8 };
static const uint8_t kPsFindStartEndFem2[] = { 8, 8, 8, 8, 8, 8, 8 };
static const uint8_t kPsAccumulateFemParticle[] = { 8, 8, 8, 8, 8, 8 };

// gpusimulationcontroller rigidDeltaAccum.cu (P9.44: the deformable/particle -> rigid
// impulse coupling; launched by PxgParticleSystemCore.cpp:1857-1910 and
// PxgFEMCore.cpp:273-318 with grid 32 x block 512):
//   accumulateDeltaVRigidFirstLaunch(const PxU64* sortedRigidIds, const PxU32* numContacts,
//     float4* deltaV, float4* blockDeltaV, PxU64* blockRigidId)
//   -> 5 device pointers = {8,8,8,8,8} = 40-byte blob.
static const uint8_t kAccumRigidFirst[] = { 8, 8, 8, 8, 8 };
//   accumulateDeltaVRigidSecondLaunch(const PxU64* sortedRigidIds, const PxU32* numContacts,
//     const float4* deltaV, const float4* blockDeltaV, const PxU64* blockRigidId,
//     PxgPrePrepDesc*, PxgSolverCoreDesc*, PxgArticulationCoreDesc*,
//     float4* solverBodyVelPool, const bool isTGS)
//   -> {8x9, 1} = 73 data bytes, isTGS byte @72, rounded to the 8-align -> 80-byte blob.
//   5.12 changed argument #9 from PxgSolverSharedDesc<IterativeSolveData>* to the
//   solver body velocity pool; same width, so the row is unchanged.
static const uint8_t kAccumRigidSecond[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 1 };
//   clearDeltaVRigidSecondLaunchMulti / accumulateDeltaVRigidSecondLaunchMultiStage1 /
//   Stage2 have NO row: PhysX 5.12's PxgParticleSystemCore dropped their launches, so
//   nothing in the engine can fetch them (ORPHANED in tools/check_disabled_kernels.py,
//   unmapped in PxgSlangKernelManifest.h).  testRigidDeltaAccum still drives their
//   ports directly.

// gpusimulationcontroller particlesystem.cu:120 (P6.6 TGS substep predictor):
//   ps_stepParticlesLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32* activeParticleSystems, const PxReal dt, const PxReal invTotalDt,
//     bool isFirstIteration, const bool isTGS,
//     const bool externalForcesEveryTgsIterationEnabled, const PxVec3 gravity)
//   PxVec3 gravity by value = 12 bytes -> {8,8,4,4,1,1,1,12} = 40-byte blob (three
//   bool bytes @24/25/26, gravity @28 after the 4-align).  Launch
//   PxgParticleSystemCore.cpp:2460.
static const uint8_t kPsStepParticles[] = { 8, 8, 4, 4, 1, 1, 1, 12 };

// gpusimulationcontroller particlesystem.cu:5731 (P6.6 TGS velocity-iter finalize):
//   ps_finalizeParticlesLaunch(const PxgParticleSystem* particleSystems,
//     const PxU32 id, const PxReal invTotalDt, PxReal velocityScale)
//   -> {8,4,4,4} = 20 data bytes, rounded to the 8-alignment (maxAlign 8) -> 24-byte
//   blob.  Launch PxgPBDParticleSystemCore.cpp:498.
static const uint8_t kPsFinalizeParticles[] = { 8, 4, 4, 4 };

// gpucommon/src/CUDA/radixSortImpl.cu (P6.1 particle contact-sort BDA):
//   radixSortDoubleCopy(const PxU64* inValue0, PxU64* outValue0, PxU32* rank0,
//     const PxU64* inValue1, PxU64* outValue1, PxU32* rank1, const PxU32* numKeys)
//     (radixSortImpl.cu:187) and radixSortDoubleCopyHigh32Bits (radixSortImpl.cu:139),
//   which has the IDENTICAL 7-device-pointer pack (only the output width differs,
//   in the kernel body), so both share this row.  numKeys is a const PxU32*
//   DEVICE POINTER (deref'd on-device), not a host scalar -> 56-byte blob.
static const uint8_t kRadixDoubleCopy[] = { 8, 8, 8, 8, 8, 8, 8 };
//   clampMaxValue(PxU32* value, const PxU32 maxValue) (MemCopyBalanced.cu:88):
//   pointer@0 + PxU32 by value@8 -> 16-byte blob.  Reuses kPtrU32 = {8,4}.

// gpucommon/src/CUDA/radixSortImpl.cu (P8.20 FEM contact-sort BDA):
//   radixSortCopyHigh32Bits(const PxU64* inValue, PxU32* outValue, PxU32* rank,
//     const PxU32* numKeys) (radixSortImpl.cu:119) and radixSortCopy, which takes
//   a PxU64* outValue instead (radixSortImpl.cu:163).  Only the output element
//   WIDTH differs, and that lives in the kernel body, not the pack — so the two
//   share this row for the same reason the twin gathers share kRadixDoubleCopy.
//   NOT aliased to kRadixDoubleCopy: that one is the SEVEN-pointer twin pack.
//   numKeys is a const PxU32* DEVICE POINTER (deref'd on-device) -> 32-byte blob.
static const uint8_t kRadixCopy[] = { 8, 8, 8, 8 };

// gpucommon/src/CUDA/radixSortImpl.cu (P9.79, the direct-GPU API shape remap):
//   radixSortCopy2(const PxU64* inValue, PxU64* outValue, PxU32* rank,
//     const PxU32 numKeys) (radixSortImpl.cu:237) and
//   radixSortCopyBits2(const PxU64* inValue, PxU32* outValue, PxU32* rank,
//     const PxU32 numKeys, const bool lowBit) (radixSortImpl.cu:218).
// NOT aliased to kRadixCopy: numKeys is a PxU32 BY VALUE here, not the
// `const PxU32*` device pointer the non-"2" gathers take -- 4 bytes, not 8.
// Both blobs round to 32; only the last argument's SIZE differs, and that is
// exactly the difference the shim packs against.
static const uint8_t kRadixCopy2[] = { 8, 8, 8, 4 };
static const uint8_t kRadixCopyBits2[] = { 8, 8, 8, 4, 1 };

// gpusimulationcontroller/src/CUDA/updateBodiesAndShapes.cu (P9.79):
//   getRigidDynamicGlobalPose / getRigidDynamicLinearVelocity /
//   getRigidDynamicAngularVelocity(void* data,
//     const PxRigidDynamicGPUIndex* gpuIndices,
//     const PxgBodySim* bodySimBufferDeviceData, const PxU32 nbElements)
// -> 0, 8, 16, 24 = 28, rounded to a 32-byte blob.
static const uint8_t kRigidGet[] = { 8, 8, 8, 4 };

// P9.93 -- the rest of the rigid direct-GPU API (updateBodiesAndShapes.cu).
// Named per family, NOT aliased to same-shaped packs of unrelated kernels.
//   getRigidDynamicLinearAcceleration / getRigidDynamicAngularAcceleration(
//     PxVec3* data, const PxRigidDynamicGPUIndex* gpuIndices,
//     const PxgRigidBodyAcceleration* accelerations, const PxU32 nbElements)
// -> 0, 8, 16, 24 = 28, rounded to a 32-byte blob.  5.12 turned them into
// gathers (5.6.1: bodySims + prevVelocities + oneOverDt, {8,8,8,8,4,4} = 40 B).
static const uint8_t kRigidGetAccel[] = { 8, 8, 8, 4 };
// 5.12: computeRigidBodyAccelerations(PxgRigidBodyAcceleration* accelerations,
//     const PxgBodySim* bodySims, const PxgBodySimVelocities* prevVelocities,
//     const PxU32 nbElements, const float oneOverDt)
// -> 0, 8, 16, 24, 28 = a 32-byte blob (auto-packed by
// PxgKernelLauncher::launchKernelThreadsAutoPackParameters).
static const uint8_t kRigidComputeAccel[] = { 8, 8, 8, 4, 4 };
// 5.12: copyRigidBodyVelocitiesToPrevious(PxgBodySimVelocities* prevVelocities,
//     const PxgBodySim* bodySims, const PxU32 nbElements) -> 20, rounded to 24.
static const uint8_t kRigidCopyPrevVel[] = { 8, 8, 4 };
//   setRigidDynamicGlobalPose(const PxTransform* data,
//     const PxRigidDynamicGPUIndex* gpuIndices,
//     const PxgUpdateActorDataDesc* updateActorDataDesc, const PxU32 nbElements,
//     const PxU32 totalNumShapes)
// -> 0, 8, 16, 24, 28 = a 32-byte blob.
static const uint8_t kRigidSetPose[] = { 8, 8, 8, 4, 4 };
//   setRigidDynamicLinearVelocity / setRigidDynamicAngularVelocity(
//     const PxVec3* data, const PxRigidDynamicGPUIndex* gpuIndices,
//     const PxgUpdateActorDataDesc* updateActorDataDesc,
//     PxgBodySimVelocities* prevVelocities, const PxU32 nbElements)
// -> 0, 8, 16, 24, 32 = 36, rounded to a 40-byte blob.
static const uint8_t kRigidSetVel[] = { 8, 8, 8, 8, 4 };
//   setRigidDynamicForce / setRigidDynamicTorque(const PxVec3* data,
//     const PxRigidDynamicGPUIndex* gpuIndices,
//     const PxgUpdateActorDataDesc* updateActorDataDesc, const PxU32 nbElements)
// -> 0, 8, 16, 24 = 28, rounded to a 32-byte blob.  kRigidGet's shape, but slot
// 2 is the update-actor desc, not the body-sim pool.
static const uint8_t kRigidSetForce[] = { 8, 8, 8, 4 };

//   getD6JointForces / getD6JointTorques(PxVec3* data,
//     const PxD6JointGPUIndex* gpuIndices, PxU32 nbElements,
//     const PxgConstraintWriteback* constraintWriteBackBuffer, PxF32 oneOverDt,
//     const PxgConstraintIdMapEntry* constraintIdMap, PxU32 constraintIdMapSize)
// -> 0, 8, 16, 24, 32, 40, 48 = 52, rounded to a 56-byte blob.  The pack is NOT
// sorted by size: two PxU32s sit between device pointers and each pads the
// pointer after it up to the next multiple of 8.
static const uint8_t kD6JointGet[] = { 8, 8, 4, 8, 4, 8, 4 };
// gpunarrowphase convexMeshMidphase.cu:1236 (P9.95):
//   evaluatePointDistancesSDFBatch(const PxgShape* gpuShapes, const PxU32* shapeRefsSDF,
//     const PxVec4* localPositionsConcatenated, const PxU32* pointCountPerShape,
//     const PxU32 maxPointCount, PxVec4* localGradientAndSDFValueConcatenated)
// packed by PxgNarrowphaseCore.cpp:8912-8920 -> pointers @0/@8/@16/@24, the PxU32
// @32, and the last pointer padded from 36 to 40 = a 48-byte blob.  kD6JointGet's
// lesson again: a PxU32 BETWEEN two pointers pads the pointer after it.
static const uint8_t kSdfPointDist[] = { 8, 8, 8, 8, 4, 8 };
// gpucommon/src/CUDA/MemCopyBalanced.cu:95 (P8.20):
//   clampMaxValues(PxU32* value0, PxU32* value1, PxU32* value2, const PxU32 maxValue)
//   -> three pointers @0/@8/@16 + a PxU32 BY VALUE @24 = 28 data bytes, rounded to
//   the 8-byte alignment the pointers impose -> 32-byte blob.  NOT the same kernel
//   as clampMaxValue (singular, MemCopyBalanced.cu:88, pack {8,4}), which keeps
//   its own kPtrU32 row.
static const uint8_t kClampMaxValues[] = { 8, 8, 8, 4 };

// gpunarrowphase/src/CUDA/convexMeshMidphase.cu:378 (P8.27):
//   midphaseGeneratePairs(PxU32 numContactManagers, PxReal toleranceLength,
//     const PxgContactManagerInput*, const PxsCachedTransform*, const PxBounds3*,
//     const PxReal* contactDistance, const PxgShape*, ConvexMeshPair*,
//     PxgPersistentContactMultiManifold*, PxsContactManagerOutput*, PxU8* stackPtr,
//     PxU32* stackOffset, PxU32* midphasePairsNum, PxU32* midphasePairsNumPadded,
//     const PxU32 stackSizeBytes)
//   -> two PxU32/PxReal by value @0/@4, twelve pointers @8..@104, a PxU32 @104
//   = 108 data bytes rounded to the pointers' 8-alignment -> 112-byte blob.
//   Argument 10 (cmOutputs) is passed and NEVER read by the kernel; it is in the
//   row because the blob must match the CUDA pack byte for byte.
static const uint8_t kCvxTriMidphase[] = { 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4 };

// gpunarrowphase/src/CUDA/pairManagement.cu:150 (P8.35):
//   initializeManifolds(float4* destination, const float4* source,
//     PxU32 dataSize, PxU32 nbTimesToReplicate)
//   -> two pointers @0/@8 + two PxU32 @16/@20 = 24-byte blob.  NOT aliased to a
//   same-shaped sibling: {8,8,4,4} also describes several particle kernels, and
//   a shared row would hide a future signature change in either.
static const uint8_t kInitManifolds[] = { 8, 8, 4, 4 };

// pairManagement.cu:45-145 (P8.37): all five removeContactManagers stages, and
// both stage-5 variants, take the SAME pack —
//   (const PxgPairManagementData* pairData, bool copyManifold)
// -> 8 @0 + 1 @8 = 9-byte blob.  Shaped like kBpDescBool but kept separate: the
// two have nothing to do with each other and a shared row would make a signature
// change in one look like a change in both.  Stages 1-4 ignore the bool; the pack
// is uniform because removeLostPairsGpuInternal builds it once and launches all
// five with it.
static const uint8_t kPairMgmt[] = { 8, 1 };

// convexTrimeshNarrowphase(cmInputs*, transformCache*, contactDistance*,
//   gpuShapes*, cvxTrimeshPair*, cvxTriNIPtr**, cvxTriContactsPtr**,
//   cvxTriMaxDepthPtr**, cvxTriIntermPtr**, orderedCvxTriIntermPtr**,
//   cvxTriSecondPassPairsPtr**, stackPtr*, nbPairsGlobal*, nbPaddedPairsGlobal*,
//   nbSecondPassPairs*, PxU32 stackSizeBytes, tempConvexTriContacts*,
//   pTempContactIndex*, maxTempMemRequirement*, midPhasePairsNeeded*,
//   PxU32 nbContactManagers)
//
// Fifteen pointers @0..@112, a PxU32 @120, then four more pointers @128..@152
// (the PxU32 forces eight bytes of padding), a PxU32 @160 -> 164, rounded to the
// largest alignment seen -> 168 BYTES.  That is under llvmpipe's 256-byte push
// range but ABOVE Vulkan's guaranteed 128, so it is portable only where the
// device reports more; nothing in the runtime enforces the cap.
//
// ARGUMENT 18 POINTS INTO PINNED HOST MEMORY, BUT hostPtrMask IS 0.
// `maxTempMemRequirement` is cuMemHostAlloc'd and read by the CPU with no copy.
// Since 5.12 the engine maps it itself with getMappedDevicePtr at all four launch
// sites (PxgNarrowphaseCore.cpp), so it arrives as a device address.  Marking it
// as well would translate it twice: a device address is in no pinned allocation,
// so translateHostPtrs refuses every launch.  (On llvmpipe a pinned buffer's
// device address equals its CPU address, which hides that.)
static const uint8_t kCvxTriCore[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
                                       4, 8, 8, 8, 8, 4 };

// sortTriangleIndices(ConvexMeshPair*, PxU32** orderedCvxTriIntermPtr,
//   PxU32 nbPairs) -> 8 @0, 8 @8, 4 @16, rounded to the largest alignment -> 24.
static const uint8_t kSortTriIndices[] = { 8, 8, 4 };

// convexTrimeshPostProcess(ConvexMeshPair*, ConvexTriNormalAndIndex**,
//   ConvexTriIntermediateData**, const PxU32**, PxU32**, PxU8* stackPtr,
//   PxU32* nbSecondPassPairs, PxgShape*) -- eight pointers, 64 bytes flat.
static const uint8_t kCvxTriPostProcess[] = { 8, 8, 8, 8, 8, 8, 8, 8 };

// convexTrimeshCorrelate(ConvexMeshPair*, PxReal**, ConvexTriNormalAndIndex**,
//   ConvexTriContacts**, PxgPersistentContactMultiManifold*,
//   PxsContactManagerOutput*, PxU32* tempCountAndOffset, PxU32 numPairs,
//   PxReal clusterBias, ConvexTriContact*, PxU32*) -- the two 4-byte scalars sit
//   at @56 and @60, and the pointer after them realigns to @64.  Total 80.
static const uint8_t kCvxTriCorrelate[] = { 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8 };

// convexTrimeshFinishContacts(pairs*, transformCache*, gpuShapes*, cmInputs*,
//   cmOutputs*, cmMultiManifold*, PxU32 numPairs, materials*, contactStream*,
//   patchStream*, forceAndIndiceStream*, bool insertAveragePoint,
//   patchAndContactCounters*, touchChangeFlags*, patchChangeFlags*,
//   startContactPatches*, startContactPoints*, startContactForces*,
//   PxU32 patchBytesLimit, PxU32 contactBytesLimit, PxU32 forceBytesLimit)
//   -- the same shape as kFinishContacts, one 1-byte bool included.  160 bytes.
static const uint8_t kCvxTriFinish[] = { 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 8, 1,
                                         8, 8, 8, 8, 8, 8, 4, 4, 4 };

// convexCorePlaneNphase_Kernel: numTests(4), 14 pointers, three PxU32 limits.
static const uint8_t kCvxCorePlane[] = { 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
                                         4, 4, 4 };

// convexCoreTetmeshNphase_Kernel32: numTests(4), seven pointers, an 80-byte writer.
static const uint8_t kCvxCoreTet[] = { 4, 8, 8, 8, 8, 8, 8, 8, 80 };

// convexCoreClothmeshNphase_Kernel32 (5.12): nine pointers, PxU32 stackSizeBytes @72,
// one pointer @80, an 80-byte PxgRigidDbContactWriter @96 (paramAlign 16) -> 176 bytes.
// 5.6.1 also passed the filter pair list and its count.  A THIRD distinct convex-core
// row -- see the note at its kRows entry for why neither of the two above fits.
static const uint8_t kCvxCoreCloth[] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8, 80 };

static const PxgKernelAbiRow kRows[] = {
    { "MemCopyBalanced", kMemCopyBalanced, uint32_t(sizeof(kMemCopyBalanced)) },
    { "convexTrimeshNarrowphase", kCvxTriCore, uint32_t(sizeof(kCvxTriCore)) },
    // P9.51b: convexHeightfieldNarrowphase (convexHeightfield.cu:273-297) declares
    // the SAME 21 parameters in the same order with the same types as
    // convexTrimeshNarrowphase (convexMesh.cu:623-647), so the blob is byte-for-byte
    // the same 168 bytes and argument 18 is the same already mapped pointer.  Sharing
    // the row is therefore the accurate description, not a shortcut -- and it means
    // a future edit to the trimesh signature cannot leave this one behind.
    { "convexHeightfieldNarrowphase", kCvxTriCore, uint32_t(sizeof(kCvxTriCore)) },
    // P9.52b-6: sphereHeightfieldNarrowphase (convexHeightfield.cu:791-818) declares
    // the SAME 21 parameters in the same order with the same types as the two rows
    // above, so the blob is byte-for-byte the same 168 bytes and argument 18 is the
    // same already mapped pointer.  THREE kernels now share this row, which is the
    // accurate description rather than a shortcut: a future edit to any one of the
    // three signatures cannot leave the others behind.
    { "sphereHeightfieldNarrowphase", kCvxTriCore, uint32_t(sizeof(kCvxTriCore)) },
    // P9.66b: the FOURTH sharer.  sphereTrimeshNarrowphase (convexMesh.cu:763-788)
    // declares the same 21 parameters in the same order with the same types as
    // convexTrimeshNarrowphase (:623-647); only the typedef spellings differ
    // (SphereMeshPair / ConvexMeshPair are two names for one struct,
    // convexNpCommon.h:140-143).  Same 168-byte blob, same already mapped pointer
    // at argument 18.
    { "sphereTrimeshNarrowphase", kCvxTriCore, uint32_t(sizeof(kCvxTriCore)) },
    // P9.67c: convexCorePlaneNphase_Kernel (convexCoreCollision.cu:449-468).
    // 18 arguments: numTests, 14 device pointers, three PxU32 byte limits = 136 B.
    // NOT the convex-plane row, which is 144 -- that kernel also takes
    // cmPersistentManifolds and toleranceLength, and this one takes neither.
    { "convexCorePlaneNphase_Kernel", kCvxCorePlane, uint32_t(sizeof(kCvxCorePlane)) },
    // P9.69c: convexCoreConvexNphase_Kernel takes the SAME eighteen arguments in the
    // same order (convexCoreCollision.cu:497-516 vs :449-468); the two launch sites
    // differ only in the block size.  Sharing the row keeps them from drifting.
    { "convexCoreConvexNphase_Kernel", kCvxCorePlane, uint32_t(sizeof(kCvxCorePlane)) },
    // P9.70c: the THIRD sharer.  convexCoreTrimeshNphase_Kernel32
    // (convexCoreCollision.cu:918-937) declares the same eighteen arguments in the
    // same order as the two rows above; the launch sites differ only in the block
    // shape -- (32,4,1) here against (1024,1,1) and (512,1,1).  Verified argument by
    // argument against PxgNarrowphaseCore.cpp:963-983 rather than by resemblance,
    // because P9.48d is what a wrong row costs: pushConstantSizeFor() returns 0 and
    // every launch is REFUSED IN SILENCE, with the whole suite still green.
    { "convexCoreTrimeshNphase_Kernel32", kCvxCorePlane, uint32_t(sizeof(kCvxCorePlane)) },
    // P9.72: convexCoreTetmeshNphase_Kernel32 does NOT share kCvxCorePlane, and the
    // name is the only reason one would think it does.  It is a rigid-vs-SOFTBODY
    // kernel (convexCoreCollision.cu:1095-1104) with NINE arguments, the last of them
    // PxgRigidDbContactWriter (5.12; PxgFEMContactWriter in 5.6.1) BY VALUE -- nine
    // device pointers + PxU32 maxNumContacts + a 4-byte tail pad = 80 bytes (pinned in
    // tests/testDeformableRef512.cpp).  numTests 4 @0, seven pointers @8..@56, the
    // writer at @64 (already 16-aligned, so paramAlign moves nothing) -> 144 bytes.
    { "convexCoreTetmeshNphase_Kernel32", kCvxCoreTet, uint32_t(sizeof(kCvxCoreTet)) },
    // P9.74: convexCoreClothmeshNphase_Kernel32 (convexCoreCollision.cu, 5.12)
    // shares NEITHER row, and both near-misses are worth naming because either would
    // have been silent.  It is not kCvxCorePlane (136 B): it has twelve arguments,
    // not eighteen, and ends in a struct rather than three PxU32.  It is not
    // kCvxCoreTet (144 B) either, even though both end in the same 80-byte
    // PxgRigidDbContactWriter: this one leads with the midphase stack pointer and its
    // pair count instead of a numTests scalar, and carries stackSizeBytes +
    // stackSizeNeededOnDevice that the tetmesh kernel does not take at all.
    //   5.12: nine pointers @0..@64, stackSizeBytes 4 @72, stackSizeNeededOnDevice
    //   @80, the writer at @96 (paramAlign(80) = 16 pads 88 -> 96) -> 176 bytes.
    //   (5.6.1 also had filterPairs + nbFilterPairs; 5.12 moved the filter onto the
    //   cloth.)
    { "convexCoreClothmeshNphase_Kernel32", kCvxCoreCloth, uint32_t(sizeof(kCvxCoreCloth)) },
    { "sortTriangleIndices", kSortTriIndices, uint32_t(sizeof(kSortTriIndices)) },
    { "convexTrimeshPostProcess", kCvxTriPostProcess, uint32_t(sizeof(kCvxTriPostProcess)) },
    // P9.51c: convexHeightfieldPostProcess (convexMeshPostProcess.cu:585-593)
    // declares the same eight pointers in the same order as convexTrimeshPostProcess
    // (:240-248), so the 64-byte blob is identical and the row is shared.
    { "convexHeightfieldPostProcess", kCvxTriPostProcess, uint32_t(sizeof(kCvxTriPostProcess)) },
    { "convexTrimeshCorrelate", kCvxTriCorrelate, uint32_t(sizeof(kCvxTriCorrelate)) },
    { "convexTrimeshFinishContacts", kCvxTriFinish, uint32_t(sizeof(kCvxTriFinish)) },
    { "translateAABBsLaunch", kTranslateAABBs, uint32_t(sizeof(kTranslateAABBs)) },
    { "clearNewFlagLaunch", kOnePtr, 1u },
    { "bpSignalComplete", kOnePtr, 1u },
    { "markCreatedPairsLaunch", kOnePtr, 1u },
    // Incremental-SAP path (moved shapes): all take a single PxgBroadPhaseDesc*
    // device pointer (BDA), so kOnePtr = {8} matches the void** engine ABI.
    { "markUpdatedPairsLaunch", kOnePtr, 1u },
    { "markUpdatedPairsLaunch2", kOnePtr, 1u },
    { "markRemovedPairsLaunch", kOnePtr, 1u },
    { "markRemovedPairsProjectionsLaunch", kOnePtr, 1u },
    { "computeIncrementalComparisonHistograms_Stage1", kOnePtr, 1u },
    { "computeIncrementalComparisonHistograms_Stage2", kOnePtr, 1u },
    { "performIncrementalSAP", kOnePtr, 1u },
    { "initializeSapBox1DLaunch", kSapBoxInit, uint32_t(sizeof(kSapBoxInit)) },
    { "initializeRadixRanks", kOnePtr, 1u },
    { "updateHandles", kOnePtr, 1u },
    { "radixSortMultiBlockLaunchWithCount", kRadixDesc, uint32_t(sizeof(kRadixDesc)) },
    { "radixSortMultiCalculateRanksLaunchWithCount", kRadixDesc, uint32_t(sizeof(kRadixDesc)) },
    { "createRegionsKernel", kOnePtr, 1u },
    { "computeEndPtsHistogram", kBpDescBool, uint32_t(sizeof(kBpDescBool)) },
    { "outputEndPtsHistogram", kBpDescBool, uint32_t(sizeof(kBpDescBool)) },
    { "computeRegionsHistogram", kOnePtr, 1u },
    { "outputRegionsHistogram", kOnePtr, 1u },
    { "writeOutOverlapChecksForInsertedBoundsRegionsHistogram", kOnePtr, 1u },
    { "computeOverlapChecksForRegionsHistogram", kOnePtr, 1u },
    { "outputOverlapChecksForRegionHistogram", kOnePtr, 1u },
    { "generateFoundPairsForNewBoundsRegion", kOnePtr, 1u },
    { "accumulateReportsStage_1", kOnePtr, 1u },
    { "accumulateReportsStage_2", kOnePtr, 1u },
    { "copyReports", kOnePtr, 1u },
    { "computeStartAndActiveRegionHistogram", kOnePtr, 1u },
    { "writeOutStartAndActiveRegionHistogram", kOnePtr, 1u },
    { "outputOrderedActiveRegionHistogram", kOnePtr, 1u },
    { "computeStartRegionsHistogram", kOnePtr, 1u },
    { "outputStartRegionsHistogram", kOnePtr, 1u },
    { "initStaticKinematics", kInitStaticKin, uint32_t(sizeof(kInitStaticKin)) },
    { "ZeroBodiesTGS", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "initializeSolverVelocitiesTGS", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "computeAverageSolverBodyVelocityTGS", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "applyTGSSubstepGravity", kTwoPtrVec3, uint32_t(sizeof(kTwoPtrVec3)) },
    { "propagateAverageSolverBodyVelocityTGS", kPropagateAvg, uint32_t(sizeof(kPropagateAvg)) },
    { "writeBackBodiesTGS", kWriteBackTGS, uint32_t(sizeof(kWriteBackTGS)) },
    { "solveWholeIslandTGS", kSolveWholeIslandTGS, uint32_t(sizeof(kSolveWholeIslandTGS)) },
    { "concludeBlocksTGS", kConcludeBlocksTGS, uint32_t(sizeof(kConcludeBlocksTGS)) },
    { "writebackBlocksTGS", kConcludeBlocksTGS, uint32_t(sizeof(kConcludeBlocksTGS)) },
    { "solveStaticBlockTGS", kSolveStaticBlockTGS, uint32_t(sizeof(kSolveStaticBlockTGS)) },
    { "propagateStaticSolverBodyVelocitiesTGS", kSolveStaticBlockTGS, uint32_t(sizeof(kSolveStaticBlockTGS)) },
    { "solveBlockUnified", kSolveBlockUnified, uint32_t(sizeof(kSolveBlockUnified)) },
    { "markActiveSlabTGS", kMarkActiveSlabTGS, uint32_t(sizeof(kMarkActiveSlabTGS)) },
    // gpusolver PGS solver kernels (P5 Step 5 BDA)
    { "ZeroBodies", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "solveBlockPartition", kSolveBlockPartitionPGS, uint32_t(sizeof(kSolveBlockPartitionPGS)) },
    { "artiSolveBlockPartition", kArtiSolveBlockPartitionPGS, uint32_t(sizeof(kArtiSolveBlockPartitionPGS)) },
    { "concludeBlocks", kDescsIslandPGS, uint32_t(sizeof(kDescsIslandPGS)) },
    { "writebackBlocks", kDescsIslandPGS, uint32_t(sizeof(kDescsIslandPGS)) },
    { "writeBackBodies", kDescsIslandPGS, uint32_t(sizeof(kDescsIslandPGS)) },
    { "computeAverageSolverBodyVelocity", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "propagateSolverBodyVelocity", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "markActiveSlabPGS", kMarkActiveSlabPGS, uint32_t(sizeof(kMarkActiveSlabPGS)) },
    { "solveStaticBlock", kSolveStaticBlockPGS, uint32_t(sizeof(kSolveStaticBlockPGS)) },
    { "propagateStaticSolverBodyVelocities", kPropagateStaticPGS, uint32_t(sizeof(kPropagateStaticPGS)) },
    { "integrateCoreParallelLaunchTGS", kIntegrateTGS, uint32_t(sizeof(kIntegrateTGS)) },
    { "integrateCoreParallelLaunch", kIntegrateTGS, uint32_t(sizeof(kIntegrateTGS)) },
    // aggregate.cu, the GPU broadphase's aggregate path (P9.92, aggregateBda.spv);
    // launched by PxgAABBManager.cpp:679-764 and :1223-1363 when an aggregate exists
    { "updateDirtyAggregate", kAggUpdateDirty, uint32_t(sizeof(kAggUpdateDirty)) },
    { "clearDirtyAggregates", kAggClearDirty, uint32_t(sizeof(kAggClearDirty)) },
    { "markAggregateBoundsUpdatedBitmap", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "updateAggregateBounds", kAggThreePtr, uint32_t(sizeof(kAggThreePtr)) },
    { "markAddedAndDeletedAggregatedBounds", kAggMarkAddedDeleted, uint32_t(sizeof(kAggMarkAddedDeleted)) },
    { "sortAndUpdateAggregateProjections", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "doSelfCollision", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "doAggPairCollisions", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "aggCopyReports", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "addAggPairsStage1", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "addAggPairsStage2", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "removeAggPairsStage1", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "removeAggPairsStage2", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "removeAggPairsStage3", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    // accumulateThresholdStream.cu, the force-threshold reporting pipeline (P9.91,
    // thresholdStreamBda.spv); launched by PxgCudaSolverCore.cpp:1666-1845 and
    // PxgTGSCudaSolverCore.cpp:1790-1969 when mHasForceThresholds
    { "bodyInputAndRanksSingleBlockLaunch", kThresholdRadix, uint32_t(sizeof(kThresholdRadix)) },
    { "bodyInputAndRanksBlocksLaunch", kThresholdRadix, uint32_t(sizeof(kThresholdRadix)) },
    { "initialRanksAndBodyIndexB", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "initialRanksAndBodyIndexA", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "reorganizeThresholdElements", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "computeAccumulateThresholdStream", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "outputAccumulateThresholdStream", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "writeoutAccumulatedForcePerObject", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "computeExceededForceThresholdElementIndice", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "outputExceededForceThresholdElementIndice", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "setThresholdElementsMask", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "computeThresholdElementMaskIndices", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "outputThresholdPairsMaskIndices", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    { "createForceChangeThresholdElements", kOnePtr, uint32_t(sizeof(kOnePtr)) },
    // solverMultiBlock.cu DMA-back glue (P5 Step 5 BDA)
    { "dmaBackChangedElems", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    // constraintBlockPrePrep.cu: clearFrictionPatchCounts (P5 Step 5 BDA)
    { "clearFrictionPatchCounts", kTwoPtrU32, uint32_t(sizeof(kTwoPtrU32)) },
    // gpusimulationcontroller: updateTransformAndBoundArray.cu / updateBodiesAndShapes.cu
    { "updateTransformCacheAndBoundArrayLaunch", kOnePtr, 1u },
    { "updateBodiesLaunch", kOnePtr, 1u },
    // updateBodiesAndShapes.cu:909 -- updateBodyExternalVelocitiesLaunch(
    //   const PxgUpdatedBodiesDesc*) (P9.93; PxgSimulationCore.cpp:2313)
    { "updateBodyExternalVelocitiesLaunch", kOnePtr, 1u },
    { "updateChangedAABBMgrHandlesLaunch", kOnePtr, 1u },
    // P9.79 -- the DIRECT-GPU API family.  Every row below was missing, and every
    // one of these kernels was refused on every launch, because until
    // PXG_SCENE=directapi existed nothing in this project raised
    // PxSceneFlag::eENABLE_DIRECT_GPU_API and so nothing ever launched them.
    //
    // updateBodiesLaunchDirectAPI takes the same single PxgNewBodiesDesc* as
    // updateBodiesLaunch (PxgSimulationCore.cpp:2349 selects between the two on
    // getEnableDirectGPUAPI()); mergeChangedAABBMgrHandlesLaunch takes its buffers
    // as launch arguments since 5.13.
    { "updateBodiesLaunchDirectAPI", kOnePtr, 1u },
    { "mergeChangedAABBMgrHandlesLaunch", kMergeAabbHandles, uint32_t(sizeof(kMergeAabbHandles)) },
    // P9.95 -- the direct-GPU API's between-steps merge of new / re-inserted shapes
    // (PxgSimulationController::mergeBoundsAndTransformsChanges, :725-764); first
    // launched by PXG_SCENE=directapimerge.  hostPtrMask 0 (see kMergeTcBound).
    { "mergeTransformCacheAndBoundArrayChanges", kMergeTcBound, uint32_t(sizeof(kMergeTcBound)) },
    // P9.42: the frozen/unfrozen compaction trio, same one-pointer list
    // (PxgSimulationCore.cpp:2656-2660, :2695-2706)
    { "computeFrozenAndUnfrozenHistogramLaunch", kOnePtr, 1u },
    { "outputFrozenAndUnfrozenHistogram", kOnePtr, 1u },
    { "createFrozenAndUnfrozenArray", kOnePtr, 1u },
    { "updateShapesLaunch", kUpdateShapes, uint32_t(sizeof(kUpdateShapes)) },
    // updateBodiesAndShapes.cu: updateJointsLaunch(const PxgUpdatedJointsDesc*)
    // -> single device pointer {8} (P5 Step 5 tranche 12: the joint CPU->GPU scatter)
    { "updateJointsLaunch", kOnePtr, 1u },
    // updateBodiesAndShapes.cu:228 newArticulationsLaunch(
    //     const PxgUpdateArticulationDesc*, const PxReal* dofData)
    // -> kTwoPtr (16 bytes).  hostPtrMask stays 0: the descriptor is a device
    // buffer address and the engine already resolves dofData through
    // getMappedDevicePtr before the launch (PxgSimulationCore.cpp:2376), so
    // neither argument reaches us as a raw pinned-host pointer.  (P8.65)
    { "newArticulationsLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    // updateBodiesAndShapes.cu (5.13): markArticulationSlotsEmptyLaunch(
    //     PxgArticulation*, const PxU32* slots, PxU32 nbSlots).  slots is a pinned host
    // array the engine maps itself (PxgSimulationCore::markRemovedArticulationSlotsEmpty
    // -> getMappedDeviceConstPtr), so hostPtrMask stays 0.
    { "markArticulationSlotsEmptyLaunch", kTwoPtrU32, uint32_t(sizeof(kTwoPtrU32)) },
    // updateBodiesAndShapes.cu:559 updateArticulationsLaunch -- the per-frame
    // dirty scatter.  Grid ceil(nbSimUpdates/8) x block (32,8,1)
    // (NEW_ARTICULATION = 256, PxgSimulationCore.cpp:2446-2451).  (P8.124)
    { "updateArticulationsLaunch", kUpdateArticulations, uint32_t(sizeof(kUpdateArticulations)) },
    // forwardDynamic2.cu:1056 computeUnconstrainedVelocities1TLaunch(
    //     const PxgArticulationCoreDesc*, const bool directAPI,
    //     const bool recomputeBlockFormat)
    // -> 16-byte blob.  hostPtrMask 0: the descriptor is a device buffer address
    // (PxgArticulationCore.cpp:426) and the other two arguments are bytes.
    // Launched block (32, 2, 1), grid ceil(nbArticulations / 64).  (P8.83)
    { "computeUnconstrainedVelocities1TLaunch", kArtiDescTwoBool, uint32_t(sizeof(kArtiDescTwoBool)) },
    // forwardDynamic2.cu:1312 computeUnconstrainedSpatialInertiaLaunchPartial1T(
    //     const PxgArticulationCoreDesc*)
    // -> kOnePtr.  Same launch geometry as the velocity kernel above -- block
    // (32, 2, 1), grid ceil(nbArticulations / 64) -- but a single argument, and
    // it reads dt / gravity / isExternalForcesEveryTgsIterationEnabled out of the
    // descriptor rather than taking them as parameters.  (P8.85)
    { "computeUnconstrainedSpatialInertiaLaunchPartial1T", kOnePtr, 1u },
    // forwardDynamic2.cu:1667 computeUnconstrainedSpatialInertiaLaunch1T(
    //     const PxgArticulationCoreDesc*)
    // -> kOnePtr, the same single descriptor pointer.  The LAUNCH GEOMETRY is not
    // the same: block (32, 1, 1) and grid num1TBlocks * 2, i.e. one warp per block
    // and twice as many blocks (PxgArticulationCore.cpp).  Same total warps, but a
    // port that reuses the partial kernel's warps-per-block of 2 processes half the
    // articulations.  (P8.88)
    { "computeUnconstrainedSpatialInertiaLaunch1T", kOnePtr, 1u },
    // forwardDynamic2.cu:1736 computeMassMatrix1T(const PxgArticulationCoreDesc*)
    // -> kOnePtr again, and the same (32, 1, 1) / num1TBlocks * 2 geometry as the
    // kernel above.  Here one warp per block is not just the launch shape: the
    // staged scatter's shared arrays are per BLOCK, so a second warp would
    // overwrite the first one's staging slots.  (P8.91c)
    { "computeMassMatrix1T", kOnePtr, 1u },
    // forwardDynamic2.cu:2358 computeUnconstrainedAccelerationsLaunch1T(
    //     PxgArticulationCoreDesc*)
    // -> kOnePtr.  The geometry goes BACK to block (32, 2, 1) and grid
    // num1TBlocks (PxgArticulationCore.cpp:479, numWarpsPerBlock =
    // COMPUTE_UNCONSTRAINED_VELOCITES / 32 == 2) -- the shape of the partial
    // kernel, not of the two (32, 1, 1) kernels between them.  (P8.92c)
    { "computeUnconstrainedAccelerationsLaunch1T", kOnePtr, 1u },
    // forwardDynamic2.cu:3794 dmaBackArticulationDataLaunch(
    //     PxgArticulationCoreDesc*, PxgArticulationOutputDesc*)
    // -> kTwoPtr.  Block (32, 2, 1), grid ceil(nbActiveArticulations / 2)
    // (PxgArticulationCore.cpp:1007).  This is the kernel that fills the PINNED
    // staging buffer the host copies into every link's bodyCore->body2World, so
    // a refused launch does not leave the pose stale -- it overwrites it with
    // whatever the staging buffer held.  (P8.93)
    { "dmaBackArticulationDataLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    // forwardDynamic2.cu:3873 stepArticulation1TTGS(
    //     const PxgArticulationCoreDesc*, PxReal stepDt)
    // -> pointer@0 + float by value@8 = 16-byte blob, the kPtrU32 shape (the row
    // describes sizes, not types).  Block (32, 2, 1), grid
    // ceil(nbActiveArticulations / 64), launched once per TGS position
    // iteration from PxgTGSCudaSolverCore::solveContactMultiBlockParallel with
    // stepDt = dt / nbPositionIterations.  (P8.94d)
    { "stepArticulation1TTGS", kPtrU32, uint32_t(sizeof(kPtrU32)) },
    // forwardDynamic2.cu:3077 updateBodiesLaunch_Part2(
    //     const PxgArticulationCoreDesc*, PxReal dt, bool integrate)
    // -> pointer@0 + float@8 + bool@12 = 16-byte blob, the kSapBoxInit shape
    // (the row describes sizes, not meanings).  Grid
    // (num1TBlocks, 1, ceil(maxLinks / 4)), block (32, 2, 4) -- the
    // articulation chain's first Z dimension (PxgArticulationCore.cpp:953-965).
    // (P8.95b)
    { "updateBodiesLaunch_Part2", kSapBoxInit, uint32_t(sizeof(kSapBoxInit)) },
    // forwardDynamic2.cu:3205 updateBodiesLaunch_Part3: the same three arguments,
    // block (32, 2, 1), grid ceil(nbArticulations / 64) (PxgArticulationCore.cpp:969-996). (P9.43a)
    { "updateBodiesLaunch_Part3", kSapBoxInit, uint32_t(sizeof(kSapBoxInit)) },
    // forwardDynamic2.cu:3047 updateBodiesLaunch1T: the first stage, same pack and
    // launch shape (PxgArticulationCore.cpp:902-934). (P9.43b)
    { "updateBodiesLaunch1T", kSapBoxInit, uint32_t(sizeof(kSapBoxInit)) },
    // internalConstraints2.cu:3371 artiSumInternalContactAndJointBatches1Launch(
    //     const PxgArticulationCoreDesc*, PxgPrePrepDesc*, PxU32 nbArticulations)
    // -> two pointers + a PxU32 by value = 24-byte blob, the kTwoPtrU32 shape.
    // Grid (32, 1, 1) FIXED, block (512, 1, 1)
    // (PxgArticulationCore.cpp:305/330).  (P8.96a)
    { "artiSumInternalContactAndJointBatches1Launch", kTwoPtrU32, uint32_t(sizeof(kTwoPtrU32)) },
    // internalConstraints2.cu:3390 artiSumInternalContactAndJointBatches2Launch(
    //     const PxgArticulationCoreDesc*, PxgSolverCoreDesc*, PxgPrePrepDesc*,
    //     PxgConstraintPrepareDesc*, PxU32 nbArticulations)
    // -> four pointers + a PxU32 by value = 40-byte blob.  Same fixed
    // 32-block x 512-thread launch as its pair.  (P8.96b)
    { "artiSumInternalContactAndJointBatches2Launch", kFourPtrU32, uint32_t(sizeof(kFourPtrU32)) },
    // internalConstraints2.cu:3441 artiSumSelfContactAndJointBatches(
    //     const PxgArticulationCoreDesc*, PxgSolverCoreDesc*, PxgPrePrepDesc*,
    //     PxgConstraintPrepareDesc*, PxU32 nbArticulations)
    // -> the SAME signature and 40-byte blob as its static twin, launched
    // back to back with it on the solver stream (PxgArticulationCore.cpp:362).
    // (P8.96c)
    { "artiSumSelfContactAndJointBatches", kFourPtrU32, uint32_t(sizeof(kFourPtrU32)) },
    // internalConstraints2.cu:1200 setupInternalConstraintLaunch1T(
    //     PxgArticulationCoreDesc*, PxReal stepDt, PxReal dt, PxReal invDt,
    //     bool isTGSSolver)
    // -> the kArtiSetupInternal row above.  Grid ceil(nbArticulations / 32),
    // block (32, 1, 1) -- numWarpsPerBlock = 1 on the host
    // (PxgArticulationCore.cpp:492-517), the P8.88 one-warp shape.  (P8.97d)
    { "setupInternalConstraintLaunch1T", kArtiSetupInternal, uint32_t(sizeof(kArtiSetupInternal)) },
    // internalConstraints2.cu:2777 artiSolveInternalTendonAndMimicJointConstraints1T(
    //     const PxgArticulationCoreDesc*, PxReal biasCoefficient, PxReal dt,
    //     PxReal recipDt, bool velocityIteration, bool isTGS)
    // -> the kArtiSolveTM row above.  Grid ceil(nbArticulations / 32), block
    // (32, 1, 1) -- SOLVE_INTERNAL_CONSTRAINTS = 32, numWarpsPerBlock = 1
    // (PxgArticulationCore.cpp:634-637), launched once per solver iteration
    // when the config gate mDoSpatialTendonsFixedTendonsMimicJoints is on.
    // (P8.98c)
    { "artiSolveInternalTendonAndMimicJointConstraints1T", kArtiSolveTM, uint32_t(sizeof(kArtiSolveTM)) },
    // internalConstraints2.cu:4107 artiPropagateRigidImpulsesAndSolveSelfConstraintsTGS1T
    // -> the kArtiSolveSelf row above.  Grid ceil(nbArticulations / 32), block
    // (32, 1, 1) -- one warp per block, the per-warp slice index is blockIdx.x
    // directly.  Launched once per solver iteration (PxgArticulationCore.cpp).
    // doFriction is ignored on the TGS path.  (P8.99c)
    { "artiPropagateRigidImpulsesAndSolveSelfConstraintsTGS1T", kArtiSolveSelf, uint32_t(sizeof(kArtiSolveSelf)) },
    { "artiPropagateRigidImpulsesAndSolveSelfConstraints1T", kArtiSolveSelf, uint32_t(sizeof(kArtiSolveSelf)) },
    // internalConstraints2.cu:2841 artiSolveInternalConstraintsTGS1T
    // -> the kArtiSolveInternalTGS row above.  Grid ceil(nbArticulations / 32),
    // block (32, 1, 1) -- SOLVE_INTERNAL_CONSTRAINTS = 32, numWarpsPerBlock = 1
    // (PxgArticulationCore.cpp:634-637, launch :699-718), once per solver
    // iteration when the config gate (doFDPL || doStatic || velLimit != NONE)
    // is on.  (P8.100d)
    { "artiSolveInternalConstraintsTGS1T", kArtiSolveInternalTGS, uint32_t(sizeof(kArtiSolveInternalTGS)) },
    // internalConstraints2.cu:2820 artiSolveInternalConstraints1T -- the PGS
    // twin, IDENTICAL extern signature (elapsedTime/extEvery bytes dead on
    // the PGS path; biasCoefficient reaches the template UNCLAMPED).  Same
    // launch shape.  (P8.123d)
    { "artiSolveInternalConstraints1T", kArtiSolveInternalTGS, uint32_t(sizeof(kArtiSolveInternalTGS)) },
    // forwardDynamic2.cu:3643/:3759 -- the averageDeltaV pair.  Grid
    // ceil(nbArticulations/64) x block (32,2,1); the velocity kernel's grid
    // is (ceil(nb/64), nbSlabs).  (P8.101b/c)
    { "artiPropagateImpulses2TGS", kArtiPropImp2, uint32_t(sizeof(kArtiPropImp2)) },
    { "artiPropagateVelocityTGS", kArtiPropVel, uint32_t(sizeof(kArtiPropVel)) },
    // P8.109: the PGS twins share the TGS rows byte for byte
    { "artiPropagateImpulses2PGS", kArtiPropImp2, uint32_t(sizeof(kArtiPropImp2)) },
    { "artiPropagateVelocity", kArtiPropVel, uint32_t(sizeof(kArtiPropVel)) },
    { "artiSaveVelocity1TPGS", kOnePtr, 1u },
    { "artiComputeDependencies", kPtrU32, uint32_t(sizeof(kPtrU32)) },
    { "computeArtiCOM", kArtiCom, uint32_t(sizeof(kArtiCom)) },
    { "computeArtiDenseJacobians", kDenseJac, uint32_t(sizeof(kDenseJac)) },
    { "computeArtiCentroidalMomentumMatrices", kCentroidal, uint32_t(sizeof(kCentroidal)) },
    { "computeArtiGravityForces", kGravityForces, uint32_t(sizeof(kGravityForces)) },
    { "computeArtiCentrifugalForces", kCentrifugal, uint32_t(sizeof(kCentrifugal)) },
    { "computeArtiMassMatrices", kCentrifugal, uint32_t(sizeof(kCentrifugal)) },  // P8.116: same five params (5.12)
    { "artiUpdateKinematic", kUpdateKin, uint32_t(sizeof(kUpdateKin)) },
    { "getArtiDofStates", kGetSet6, uint32_t(sizeof(kGetSet6)) },
    { "getArtiTransformStates", kGetSet6, uint32_t(sizeof(kGetSet6)) },
    { "getArtiVelocityStates", kGetSet6, uint32_t(sizeof(kGetSet6)) },
    { "getArtiSpatialForceStates", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "setArtiDofStates", kGetSet6, uint32_t(sizeof(kGetSet6)) },
    { "setArtiRootGlobalPoseState", kThreePtrU32, uint32_t(sizeof(kThreePtrU32)) },
    { "setArtiRootVelocityState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "setArtiLinkForceState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "setArtiLinkTorqueState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    // 5.12, OVD snapshot readback (articulationDirectGpuApi.cu:520/:549):
    // (scDesc, PxVec3* data, PxArticulationGPUIndex*, PxU32 nbElements, PxU32 maxLinks)
    { "getArtiLinkForceState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "getArtiLinkTorqueState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "getArtiTendonState", kGetSet6, uint32_t(sizeof(kGetSet6)) },
    { "setArtiTendonState", kGetSet6, uint32_t(sizeof(kGetSet6)) },
    { "getArtiSpatialTendonAttachmentState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "setArtiSpatialTendonAttachmentState", kGetSet5, uint32_t(sizeof(kGetSet5)) },
    { "getArtiFixedTendonJointState", kThreePtrU32, uint32_t(sizeof(kThreePtrU32)) },
    { "setArtiFixedTendonJointState", kThreePtrU32, uint32_t(sizeof(kThreePtrU32)) },
    { "preIntegrationLaunchTGS", kPreIntegrateTGS, uint32_t(sizeof(kPreIntegrateTGS)) },
    { "preIntegrationLaunch", kPreIntegratePGS, uint32_t(sizeof(kPreIntegratePGS)) },
    // gpusolver contact/joint constraint prep (P5 Step 4 BDA; PGS twins P5 Step 5)
    { "rigidSumInternalContactAndJointBatches1", kPtrU32, uint32_t(sizeof(kPtrU32)) },
    { "rigidSumInternalContactAndJointBatches2", kThreePtrU32, uint32_t(sizeof(kThreePtrU32)) },
    { "constraintContactBlockPrePrepLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "constraint1DBlockPrePrepLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "constraint1DPrePrepLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "contactConstraintBlockPrepareParallelLaunchTGS", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "artiTGSContactConstraintBlockPrepareLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "artiContactConstraintBlockPrepareLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "artiTGSJointConstraintBlockPrepareParallelLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "artiJointConstraintBlockPrepareParallelLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "artiOutputVelocity", kTwoPtrBool, uint32_t(sizeof(kTwoPtrBool)) },
    { "artiPushImpulse", kOnePtr, 1u },
    { "artiApplyTgsSubstepForces", kPtrU32, uint32_t(sizeof(kPtrU32)) },
    { "contactConstraintBlockPrepareParallelLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "jointConstraintBlockPrepareParallelLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    // jointConstraintBlockPrepareParallelLaunchTGS (P5 Step 5 tranche 13 BDA):
    // now converted to the engine ABI, taking the same
    // (PxgConstraintPrepareDesc*, PxgSolverSharedDesc<IterativeSolveDataTGS>*)
    // pointer pack as its PGS twin and the TGS contact prep
    // (PxgTGSCudaSolverCore::jointConstraintPrepareParallel L933-949), so it
    // gets the {8,8} kTwoPtr row.  This unblocks the TGS jointed scene.
    { "jointConstraintBlockPrepareParallelLaunchTGS", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    // gpunarrowphase convex-convex core + contact-stream compress (P5 Step 4 BDA)
    { "convexConvexNphase_stage1Kernel", kCvxStage1, uint32_t(sizeof(kCvxStage1)) },
    { "convexConvexNphase_stage2Kernel", kCvxStage2, uint32_t(sizeof(kCvxStage2)) },
    { "finishContactsKernel", kFinishContacts, uint32_t(sizeof(kFinishContacts)) },
    { "compressContactStage1", kCompress1, uint32_t(sizeof(kCompress1)) },
    { "compressContactStage2", kCompress2, uint32_t(sizeof(kCompress2)) },
    { "updateFrictionPatches", kFrictionPatch, uint32_t(sizeof(kFrictionPatch)) },
    { "prepareLostFoundPairs_Stage1", kLostFound1, uint32_t(sizeof(kLostFound1)) },
    { "prepareLostFoundPairs_Stage2", kLostFound2, uint32_t(sizeof(kLostFound2)) },
    { "boxBoxNphase_Kernel", kBoxBoxNphase, uint32_t(sizeof(kBoxBoxNphase)) },
    { "sphereNphase_Kernel", kSphereNphase, uint32_t(sizeof(kSphereNphase)) },
    { "convexPlaneNphase_Kernel", kConvexPlaneNphase, uint32_t(sizeof(kConvexPlaneNphase)) },
    // gpusimulationcontroller PBD particle kernels (P6.0 BDA)
    { "ps_updateUnsortedArrayLaunch", kPsUpdateUnsorted, uint32_t(sizeof(kPsUpdateUnsorted)) },
    { "ps_preIntegrateLaunch", kPsPreIntegrate, uint32_t(sizeof(kPsPreIntegrate)) },
    { "ps_preDiffuseIntegrateLaunch", kPsPreDiffuseIntegrate, uint32_t(sizeof(kPsPreDiffuseIntegrate)) },
    { "ps_integrateLaunch", kPsIntegrate, uint32_t(sizeof(kPsIntegrate)) },
    { "ps_updateUserBufferLaunch", kPsUpdateUserBuffer, uint32_t(sizeof(kPsUpdateUserBuffer)) },
    { "ps_updateMaterials", kPsUpdateMaterials, uint32_t(sizeof(kPsUpdateMaterials)) },
    // P9.1b: ps_calculateDensityAndPotentialLaunch(particleSystems*,
    //   activeParticleSystems*, bool shouldComputePotentials) -> {8,8,1}, the
    //   existing kTwoPtrBool shape (bool byte at 16, blob padded to 24).
    { "ps_calculateDensityAndPotentialLaunch", kTwoPtrBool, uint32_t(sizeof(kTwoPtrBool)) },
    // P9.1c: ps_solveDensityLaunch(particleSystems*, activeParticleSystems*,
    //   PxReal coefficient, PxReal dt) -- coefficient BEFORE dt -> {8,8,4,4},
    //   the existing kPsIntegrate shape (24-byte blob).
    { "ps_solveDensityLaunch", kPsIntegrate, uint32_t(sizeof(kPsIntegrate)) },
    // P9.1d: ps_vorticityConfinementLaunch(particleSystems*, activeParticleSystems*)
    //   -> {8,8}, the existing kTwoPtr shape (16-byte blob); and
    //   ps_solveVelocityLaunch(particleSystems*, activeParticleSystems*, PxReal dt)
    //   -> {8,8,4} (20 bytes, padded to 24).
    { "ps_vorticityConfinementLaunch", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "ps_solveVelocityLaunch", kPsUpdateUserBuffer, uint32_t(sizeof(kPsUpdateUserBuffer)) },
    // P9.8: the boundary-density pair, and their shapes do NOT match.
    //   ps_accumulateStaticDensity(particleSystems*, activeParticleSystems*)
    //     -> {8,8} = kTwoPtr (16 bytes).
    //   ps_accumulateRigidDensity(particleSystems*, sortedContactInfos*,
    //     sortedContactNormalPens*, totalNumPairs*, rangeStart*, rangeEnd*) -> six
    //     device pointers (PhysX 5.12; 5.6.1 had five).  There is no active-system
    //     list here: the rigid kernel recovers the system from the pair's ref1
    //     PxgParticleRef.  hostPtrMask 0 for both.
    { "ps_accumulateStaticDensity", kTwoPtr, uint32_t(sizeof(kTwoPtr)) },
    { "ps_accumulateRigidDensity", kPsAccumulateRigidDensity, uint32_t(sizeof(kPsAccumulateRigidDensity)) },
    // gpusimulationcontroller FEMCloth kernels (P7.0 FEMCloth free-fall BDA)
    { "cloth_preIntegrateLaunch", kClothPreIntegrate, uint32_t(sizeof(kClothPreIntegrate)) },
    { "cloth_finalizeVelocitiesLaunch", kClothFinalizeVel, uint32_t(sizeof(kClothFinalizeVel)) },
    { "cloth_sleeping", kClothSleeping, uint32_t(sizeof(kClothSleeping)), kSleepingHostPtrMask },
    { "cloth_accumulateInPlaneDampingDeltaVelocity", kClothInPlaneDamp,
      uint32_t(sizeof(kClothInPlaneDamp)) },
    { "cloth_accumulateBendingDampingDeltaVelocity", kClothBendingDamp,
      uint32_t(sizeof(kClothBendingDamp)) },
    { "cloth_applyAccumulatedDeltaVelocity", kClothApplyDamp, uint32_t(sizeof(kClothApplyDamp)) },
    // gpusimulationcontroller FEMCloth in-plane membrane energy solve (P7.1 BDA)
    { "cloth_solveNonSharedTriangleEnergyLaunch", kClothSolveTriEnergy, uint32_t(sizeof(kClothSolveTriEnergy)) },
    { "cloth_solveNonSharedTriangleEnergyClusterLaunch", kClothSolveTriEnergy, uint32_t(sizeof(kClothSolveTriEnergy)) },
    // gpusimulationcontroller FEMCloth triangle-pair shared-energy + bending solve (P7.1 tranche 2 BDA)
    { "cloth_solveTrianglePairEnergyLaunch", kClothSolveTriPairEnergy, uint32_t(sizeof(kClothSolveTriPairEnergy)) },
    { "cloth_solveTrianglePairEnergyClusterLaunch", kClothSolveTriPairEnergy, uint32_t(sizeof(kClothSolveTriPairEnergy)) },
    { "cloth_averageTrianglePairVertsLaunch", kClothAvgPairVerts, uint32_t(sizeof(kClothAvgPairVerts)) },
    // gpusimulationcontroller FEMCloth rigid-attachment prep + PGS/TGS solve (P7.1 tranche 3a BDA)
    { "cloth_rigidAttachmentPrepareLaunch", kClothRigidAttachPrep, uint32_t(sizeof(kClothRigidAttachPrep)) },
    { "cloth_solveRigidClothAttachmentLaunch", kClothRigidAttachSolve, uint32_t(sizeof(kClothRigidAttachSolve)) },
    { "cloth_queryRigidClothAttachmentReferenceCountLaunch", kClothRigidAttachQuery, uint32_t(sizeof(kClothRigidAttachQuery)) },
    { "sb_rigidAttachmentPrepareLaunch", kSbRigidAttachPrep, uint32_t(sizeof(kSbRigidAttachPrep)) },
    { "sb_queryRigidSoftAttachmentReferenceCountLaunch", kSbRigidAttachQuery, uint32_t(sizeof(kSbRigidAttachQuery)) },
    { "sb_solveRigidSoftAttachmentLaunch", kSbRigidAttachSolve, uint32_t(sizeof(kSbRigidAttachSolve)) },
    { "cloth_applyExternalDeltasLaunch", kClothApplyExtDeltas, uint32_t(sizeof(kClothApplyExtDeltas)) },
    // gpunarrowphase FEMCloth-vs-primitive contact GENERATION (P7.1 tranche 4a BDA)
    { "cloth_midphaseGenerateVertexPairsLaunch", kClothMidphaseVertPairs, uint32_t(sizeof(kClothMidphaseVertPairs)) },
    { "cloth_planeVertContactGenLaunch", kClothVertContactGen, uint32_t(sizeof(kClothVertContactGen)) },
    { "cloth_SphereVertexContactGenLaunch", kClothVertContactGen, uint32_t(sizeof(kClothVertContactGen)) },
    // P9.15a: the box vertex path takes the SAME 11-argument pack as its plane and
    // sphere siblings -- same blob, same writer by value.
    { "cloth_boxVertexContactGenLaunch", kClothVertContactGen, uint32_t(sizeof(kClothVertContactGen)) },
    // P9.15b: the TRIANGLE midphase.  Eleven arguments, the same types the softbody
    // twin takes -- but stackSizeBytes comes LAST here and third-from-last there, so
    // kSbMidphasePrimitives { 4,4,8,8,8,8,8,8,4,8,8 } must NOT be reused.
    { "cloth_midphaseGeneratePairsLaunch", kClothTriMidphase, uint32_t(sizeof(kClothTriMidphase)) },
    { "cloth_boxTriangleContactGenLaunch", kClothBoxTriCg, uint32_t(sizeof(kClothBoxTriCg)) },
    // P9.20: the SAME row, deliberately.  cloth_convexContactGenLaunch takes a
    // byte-identical 15-argument pack (femClothPrimitives.cu:1898 vs :3359) --
    // including the PxgFEMContactWriter by value whose paramAlign is 16, not 8
    // (P9.15e).  Sharing the row is what keeps that correction from having to be
    // rediscovered on the second name.
    { "cloth_convexContactGenLaunch", kClothBoxTriCg, uint32_t(sizeof(kClothBoxTriCg)) },
    // P9.21: a THIRD name on the row, and this one is NOT a twin of the other two.
    // cloth_convexVertexContactGenLaunch (femClothPrimitives.cu:2243) takes the same
    // fifteen arguments in the same order -- the only textual difference in the
    // three signatures is that this one's femClothes* is non-const -- but its BODY
    // is unrelated: it walks the hull for a closest point to a cloth VERTEX where
    // the other two run convex-vs-TRIANGLE SAT.  Sharing an ABI row is a claim
    // about the ARGUMENT PACK only; check_cuda_twin_kernels.py is what claims two
    // bodies are one, and it is deliberately not extended to this name.
    { "cloth_convexVertexContactGenLaunch", kClothBoxTriCg, uint32_t(sizeof(kClothBoxTriCg)) },
    // P9.29: a FOURTH name on the row.  cloth_SphereContactGenLaunch
    // (femClothPrimitives.cu:520) takes the same fifteen arguments in the same
    // order -- read against the launch pack at PxgNarrowphaseCore.cpp:5739, not
    // inferred from the name.  Like the vertex-convex row above this is a claim
    // about the ARGUMENT PACK only: the body runs sphere/capsule-vs-triangle and
    // is unrelated to the other three.
    { "cloth_SphereContactGenLaunch", kClothBoxTriCg, uint32_t(sizeof(kClothBoxTriCg)) },
    // gpunarrowphase FEMCloth-vs-rigid contact SORT / reorder (P7.1 tranche 4b-1 BDA)
    { "fem_reorderRigidContactsLaunch", kFemReorderRSContacts, uint32_t(sizeof(kFemReorderRSContacts)) },
    // gpusimulationcontroller FEMCloth-vs-rigid contact PREPARE + query/solve (P7.1 tranche 4b-2/3 BDA)
    { "cloth_rigidContactPrepareLaunch", kClothRigidContactPrep, uint32_t(sizeof(kClothRigidContactPrep)) },
    { "cloth_queryRigidClothContactReferenceCountLaunch", kClothRigidContactQuery, uint32_t(sizeof(kClothRigidContactQuery)) },
    { "cloth_solveRigidClothCollisionLaunch", kClothRigidContactSolve, uint32_t(sizeof(kClothRigidContactSolve)) },
    // gpunarrowphase FEMCloth SELF-collision midphase + contact GENERATION (P7.2 tranche 1 BDA)
    { "cloth_selfCollisionMidphaseVTLaunch", kClothSelfCollisionMidphase, uint32_t(sizeof(kClothSelfCollisionMidphase)) },
    { "cloth_selfCollisionMidphaseEELaunch", kClothSelfCollisionMidphase, uint32_t(sizeof(kClothSelfCollisionMidphase)) },
    // gpusimulationcontroller FEMCloth self-contact prepare + count + solve + validity (P7.2 tranche 2 BDA)
    { "cloth_clothContactPrepareLaunch", kClothClothContactPrep, uint32_t(sizeof(kClothClothContactPrep)) },
    { "cloth_queryClothClothContactVTCountLaunch", kClothClothContactQuery, uint32_t(sizeof(kClothClothContactQuery)) },
    { "cloth_queryClothClothContactEECountLaunch", kClothClothContactQuery, uint32_t(sizeof(kClothClothContactQuery)) },
    { "cloth_solveClothClothDeltaVTLaunch", kClothClothContactSolve, uint32_t(sizeof(kClothClothContactSolve)) },
    { "cloth_solveClothClothDeltaEELaunch", kClothClothContactSolve, uint32_t(sizeof(kClothClothContactSolve)) },
    { "cloth_updateClothContactValidityLaunch", kClothUpdateContactValidity, uint32_t(sizeof(kClothUpdateContactValidity)) },
    // gpusimulationcontroller FEMCloth BVH bottom-up bounds refit (P7.2 tranche 3a BDA)
    { "cloth_refitBoundLaunch", kClothRefitBound, uint32_t(sizeof(kClothRefitBound)) },
    // gpusimulationcontroller softbody (FEM-volume) free-fall predict/integrate (P8.0 BDA)
    { "sb_gm_preIntegrateLaunch", kSbPreIntegrate, uint32_t(sizeof(kSbPreIntegrate)) },
    { "sb_refitBoundLaunch", kSbRefitBound, uint32_t(sizeof(kSbRefitBound)) },
    // gpusimulationcontroller softbody free-fall chain: substep integrate + finalize + sleep (P8.0 tranche 3)
    { "sb_gm_stepSoftbodyLaunch", kSbStepSoftbody, uint32_t(sizeof(kSbStepSoftbody)) },
    { "sb_gm_finalizeVelocitiesLaunch", kSbFinalizeVelocities, uint32_t(sizeof(kSbFinalizeVelocities)) },
    { "sb_sleeping", kSbSleeping, uint32_t(sizeof(kSbSleeping)), kSleepingHostPtrMask },
    // gpusimulationcontroller softbody FEM-volume solve bracket (P8.0 tranche 4)
    { "sb_gm_zeroTetMultipliers", kSbZeroTetMultipliers, uint32_t(sizeof(kSbZeroTetMultipliers)) },
    { "sb_gm_applyExternalDeltasLaunch", kSbApplyExternalDeltasVel, uint32_t(sizeof(kSbApplyExternalDeltasVel)) },
    // gpusimulationcontroller softbody tetrahedron rotation extractors (P8.0 tranche 5)
    { "sb_gm_updateTetrahedraRotationsLaunch", kSbZeroTetMultipliers, uint32_t(sizeof(kSbZeroTetMultipliers)) },
    { "sb_updateTetrahedraRotationsLaunch", kSbZeroTetMultipliers, uint32_t(sizeof(kSbZeroTetMultipliers)) },
    // gpusimulationcontroller softbody FEM-volume constraint solve (P8.0 tranche 6)
    { "sb_gm_cp_solveTetrahedronsPartitionLaunch", kSbSolveTetraPartition, uint32_t(sizeof(kSbSolveTetraPartition)) },
    // gpusimulationcontroller softbody hex Jacobi partition (P9.95f)
    { "sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch", kSbSolveTetraJacobi, uint32_t(sizeof(kSbSolveTetraJacobi)) },
    // gpusimulationcontroller softbody step closers (P8.0 tranche 7)
    { "sb_gm_cp_averageVertsLaunch", kSbApplyExternalDeltas, uint32_t(sizeof(kSbApplyExternalDeltas)) },
    { "sb_gm_applyDeformationDeltasLaunch", kSbApplyExternalDeltas, uint32_t(sizeof(kSbApplyExternalDeltas)) },
    { "sb_gm_updateTetModelVertsLaunch", kSbZeroTetMultipliers, uint32_t(sizeof(kSbZeroTetMultipliers)) },
    // gpunarrowphase softbody-vs-rigid midphase (P8.2 tranche a)
    { "sb_midphaseGeneratePairsLaunch", kSbMidphasePrimitives, uint32_t(sizeof(kSbMidphasePrimitives)) },
    { "sb_primitiveContactGenLaunch", kSbPrimitiveContactGen, uint32_t(sizeof(kSbPrimitiveContactGen)) },
    { "sb_other_contact_remap_to_simLaunch", kSbContactRemapToSim, uint32_t(sizeof(kSbContactRemapToSim)) },
    { "sb_reorderPSContactsLaunch", kSbReorderPsContacts, uint32_t(sizeof(kSbReorderPsContacts)) },
    { "sb_rigidContactPrepareLaunch", kSbRigidContactPrep, uint32_t(sizeof(kSbRigidContactPrep)) },
    { "sb_queryRigidSoftContactReferenceCountLaunch", kSbRigidContactQuery, uint32_t(sizeof(kSbRigidContactQuery)) },
    { "sb_solveRigidSoftCollisionLaunch", kSbRigidContactSolve, uint32_t(sizeof(kSbRigidContactSolve)) },
    // gpunarrowphase softbody SELF-collision midphase (P8.4 tranche a)
    { "sb_selfCollisionMidphaseGeneratePairsLaunch", kSbSelfCollisionMidphase, uint32_t(sizeof(kSbSelfCollisionMidphase)) },
    { "sb_sbMidphaseGeneratePairsLaunch", kSbSbMidphase, uint32_t(sizeof(kSbSbMidphase)) },
    { "sb_meshMidphaseGeneratePairsLaunch", kSbMeshMidphase, uint32_t(sizeof(kSbMeshMidphase)) },
    { "sb_meshContactGenLaunch", kSbMeshContactGen, uint32_t(sizeof(kSbMeshContactGen)) },
    { "sb_heightfieldContactGenLaunch", kSbHfContactGen, uint32_t(sizeof(kSbHfContactGen)) },
    { "trimeshPlaneNarrowphase", kTriPlaneCore, uint32_t(sizeof(kTriPlaneCore)) },
    { "triangleTriangleOverlaps", kTriTriOverlap, uint32_t(sizeof(kTriTriOverlap)) },
    { "triangleTriangleCollision", kTriTriCore, uint32_t(sizeof(kTriTriCore)) },
    { "sb_heightfieldMidphaseGeneratePairsLaunch", kSbHfMidphase, uint32_t(sizeof(kSbHfMidphase)) },
    { "cloth_stepLaunch", kClothStep, uint32_t(sizeof(kClothStep)) },
    // gpunarrowphase cloth-vs-DIFFERENT-cloth midphase (P8.16)
    { "cloth_differentClothCollisionVTLaunch", kClothDifferentCloth, uint32_t(sizeof(kClothDifferentCloth)) },
    { "cloth_differentClothCollisionEELaunch", kClothDifferentCloth, uint32_t(sizeof(kClothDifferentCloth)) },
    // gpunarrowphase cloth-vs-COOKED-TRIANGLE-MESH midphase (P8.17 step 1)
    { "cloth_meshMidphaseGeneratePairsLaunch", kClothMeshMidphase, uint32_t(sizeof(kClothMeshMidphase)) },
    { "cloth_meshContactGenLaunch", kClothMeshContactGen, uint32_t(sizeof(kClothMeshContactGen)) },
    // P9.26: the VERTEX half of the same cloth-vs-cooked-mesh block.  The contact-gen
    // kernel emits nothing upstream (its `hasContacts` assignment is commented out), but
    // its argument pack is live and read every step, so the row is not optional -- see
    // tools/check_disabled_kernels.py, which keeps that reading true.
    { "cloth_midphaseVertexMeshLaunch", kClothVertMeshMidphase, uint32_t(sizeof(kClothVertMeshMidphase)) },
    // gpunarrowphase FEMCloth-vs-PARTICLE midphase + contact gen (P9.30 BDA)
    { "cloth_psMidphaseGeneratePairsLaunch", kClothPsMidphase, uint32_t(sizeof(kClothPsMidphase)) },
    { "sb_psMidphaseGeneratePairsLaunch", kSbPsMidphase, uint32_t(sizeof(kSbPsMidphase)) },
    { "sb_psContactGenLaunch", kSbPsContactGen, uint32_t(sizeof(kSbPsContactGen)) },
    { "sb_particleContactPrepareLaunch", kSbPsPrepare, uint32_t(sizeof(kSbPsPrepare)) },
    { "sb_querySBParticleContactReferenceCountLaunch", kSbPsQuery, uint32_t(sizeof(kSbPsQuery)) },
    { "sb_solveOutputSPDeltaVLaunch", kSbPsSolveSb, uint32_t(sizeof(kSbPsSolveSb)) },
    { "sb_solveOutputParticleDeltaVLaunch", kSbPsSolvePs, uint32_t(sizeof(kSbPsSolvePs)) },
    { "cloth_psContactGenLaunch", kClothPsCg, uint32_t(sizeof(kClothPsCg)) },
    // gpusimulationcontroller FEMCloth-vs-PARTICLE constraint prep + solve (P9.31 BDA)
    { "cloth_particleContactPrepareLaunch", kClothPsPrepare, uint32_t(sizeof(kClothPsPrepare)) },
    { "cloth_queryCPContactReferenceCountLaunch", kClothPsQuery, uint32_t(sizeof(kClothPsQuery)) },
    { "cloth_solveCPOutputClothDeltaVLaunch", kClothPsSolveCloth, uint32_t(sizeof(kClothPsSolveCloth)) },
    { "cloth_solveCPOutputParticleDeltaVLaunch", kClothPsSolveParticle, uint32_t(sizeof(kClothPsSolveParticle)) },
    { "cloth_meshVertexContactGenLaunch", kClothMeshVertContactGen, uint32_t(sizeof(kClothMeshVertContactGen)) },
    // P9.27: the cloth-vs-HEIGHTFIELD midphase pair, one row for two names.
    { "cloth_heightfieldMidphaseGeneratePairsLaunch", kClothHfMidphase, uint32_t(sizeof(kClothHfMidphase)) },
    { "cloth_midphaseVertexHeightfieldLaunch", kClothHfMidphase, uint32_t(sizeof(kClothHfMidphase)) },
    { "cloth_heightfieldContactGenLaunch", kClothHfContactGen, uint32_t(sizeof(kClothHfContactGen)) },
    { "cloth_heightfieldVertexContactGenLaunch", kClothHfVertContactGen, uint32_t(sizeof(kClothHfVertContactGen)) },
    // gpusimulationcontroller FEM-vs-FEM attachments (P8.19)
    { "femAttachmentPrepareLaunch", kFemAttachPrep, uint32_t(sizeof(kFemAttachPrep)) },
    { "sb_querySoftBodyAttachmentReferenceCountLaunch", kSbSoftBodyAttachQuery, uint32_t(sizeof(kSbSoftBodyAttachQuery)) },
    { "sb_solveOutputSoftBodyAttachmentDeltaVLaunch", kSbFemAttachSolve, uint32_t(sizeof(kSbFemAttachSolve)) },
    // gpusimulationcontroller FEMCloth-vs-FEMCloth attachment solve (P9.32 BDA), on the row above
    { "cloth_solveOutputAttachmentClothClothDeltaVLaunch", kClothClothAttachSolve, uint32_t(sizeof(kClothClothAttachSolve)) },
    { "cloth_queryClothClothAttachmentReferenceCountLaunch", kClothClothAttachQuery, uint32_t(sizeof(kClothClothAttachQuery)) },
    { "sb_queryClothAttachmentReferenceCountLaunch", kSbClothAttachQuery, uint32_t(sizeof(kSbClothAttachQuery)) },
    { "sb_solveOutputClothAttachmentDeltaVLaunch", kClothSbAttachSolve, uint32_t(sizeof(kClothSbAttachSolve)) },
    // gpunarrowphase softbody-vs-CLOTH midphase (P8.8)
    { "sb_clothMidphaseGeneratePairsLaunch", kSbClothMidphase, uint32_t(sizeof(kSbClothMidphase)) },
    { "sb_clothContactGenLaunch", kSbClothContactGen, uint32_t(sizeof(kSbClothContactGen)) },
    { "sb_clothVertMidphaseGeneratePairsLaunch", kSbClothVertMidphase, uint32_t(sizeof(kSbClothVertMidphase)) },
    { "sb_clothVertContactGenLaunch", kSbClothVertContactGen, uint32_t(sizeof(kSbClothVertContactGen)) },
    { "sb_clothContactPrepareLaunch", kSbClothContactPrepare, uint32_t(sizeof(kSbClothContactPrepare)) },
    { "sb_querySCContactReferenceCountLaunch", kSbClothQuery, uint32_t(sizeof(kSbClothQuery)) },
    { "sb_solveOutputSCDeltaVLaunch", kSbClothSolve, uint32_t(sizeof(kSbClothSolve)) },
    // gpunarrowphase / gpusimulationcontroller softbody SELF-collision solve chain (P8.4 tranche b)
    { "sb_fem_contact_remap_to_simLaunch", kSbFemContactRemapToSim, uint32_t(sizeof(kSbFemContactRemapToSim)) },
    { "sb_softbodyContactPrepareLaunch", kSbSsContactPrepare, uint32_t(sizeof(kSbSsContactPrepare)) },
    { "sb_querySSContactReferenceCountLaunch", kSbSsQuery, uint32_t(sizeof(kSbSsQuery)) },
    { "sb_solveOutputSSDeltaVLaunch", kSbSolveOutputSSDeltaV, uint32_t(sizeof(kSbSolveOutputSSDeltaV)) },
    // gpusimulationcontroller softbody stress field (P8.5)
    { "sb_calculateStressLaunch", kSbCalculateStress, uint32_t(sizeof(kSbCalculateStress)) },
    // gpusimulationcontroller PBD particle grid build + reorder (P6.2 BDA)
    { "ps_calculateHashLaunch", kPsCalcHash, uint32_t(sizeof(kPsCalcHash)) },
    // P9.13b: the diffuse grid build takes the identical two pointers.
    { "ps_calculateHashForDiffuseParticlesLaunch", kPsCalcHash, uint32_t(sizeof(kPsCalcHash)) },
    // P9.13c -- the three per-buffer bookkeeping kernels.  UpdateUnsorted takes
    // the two pointers only; Copy and Sum take a trailing PxU32 `count` that
    // NEITHER of them reads (diffuseParticles.cu:506, :531).  The argument is
    // transcribed into the row because the host passes it and the blob layout has
    // to match, not because the kernel wants it.
    { "ps_updateUnsortedDiffuseArrayLaunch", kPsCalcHash, uint32_t(sizeof(kPsCalcHash)) },
    { "ps_diffuseParticleOneWayCollision", kPsDiffCount, uint32_t(sizeof(kPsDiffCount)) },
    { "ps_diffuseParticleCopy", kPsDiffCount, uint32_t(sizeof(kPsDiffCount)) },
    { "ps_diffuseParticleSum", kPsDiffCount, uint32_t(sizeof(kPsDiffCount)) },
    { "ps_diffuseParticleCreate", kPsDiffCreate, uint32_t(sizeof(kPsDiffCreate)) },
    // P9.13e: both take (particleSystems, activeParticleSystems, PxVec3 gravity,
    // PxReal dt) -- the same shape as ps_preDiffuseIntegrateLaunch.
    { "ps_diffuseParticleUpdatePBF", kPsPreDiffuseIntegrate, uint32_t(sizeof(kPsPreDiffuseIntegrate)) },
    { "ps_diffuseParticleCompact", kPsPreDiffuseIntegrate, uint32_t(sizeof(kPsPreDiffuseIntegrate)) },
    { "ps_reorderDataAndFindCellStartLaunch", kPsReorder, uint32_t(sizeof(kPsReorder)) },
    // gpusimulationcontroller PBD particle self-collision + solve (P6.3 BDA)
    // ps_selfCollisionLaunch(const PxgParticleSystem*, PxU32 id) -> {8,4}
    { "ps_selfCollisionLaunch", kPsReorder, uint32_t(sizeof(kPsReorder)) },
    // ps_solveOneWayContactDeltaVLaunch(PxgParticleSystem*, const PxU32*, PxReal invDt,
    //   PxReal dt, bool isVelocityIteration) -> {8,8,4,4,1} (PhysX 5.12)
    { "ps_solveOneWayContactDeltaVLaunch", kPsSolveOneWay, uint32_t(sizeof(kPsSolveOneWay)) },
    // ps_applyDeltaLaunch(PxgParticleSystem*, const PxU32*, PxReal dt) -> {8,8,4}
    { "ps_applyDeltaLaunch", kPsUpdateUserBuffer, uint32_t(sizeof(kPsUpdateUserBuffer)) },
    // ps_updateParticleLaunch(const PxgParticleSystem*, const PxU32*, PxReal invDt,
    //   bool isVelocityIteration) -> {8,8,4,1}
    { "ps_updateParticleLaunch", kPsUpdateParticle, uint32_t(sizeof(kPsUpdateParticle)) },
    // gpusimulationcontroller/gpunarrowphase (P6.4a-1 PBD bound / cell-range)
    { "ps_updateBoundFirstPassLaunch", kPsUpdateBound1, uint32_t(sizeof(kPsUpdateBound1)) },
    { "ps_updateBoundSecondPassLaunch", kPsUpdateBound2, uint32_t(sizeof(kPsUpdateBound2)) },
    { "ps_primitivesBoundFirstPassLaunch", kPsPrimBound1, uint32_t(sizeof(kPsPrimBound1)) },
    { "ps_primitivesBoundSecondPassLaunch", kPsPrimBound2, uint32_t(sizeof(kPsPrimBound2)) },
    // gpunarrowphase (P6.4a-2 PBD particle-vs-primitive contact generator)
    { "ps_primitivesCollisionLaunch", kPsPrimCollide, uint32_t(sizeof(kPsPrimCollide)) },
    { "ps_primitivesDiffuseCollisionLaunch", kPsPrimDiffuseCollide, uint32_t(sizeof(kPsPrimDiffuseCollide)) },
    { "ps_convexCollisionLaunch", kPsConvexCollide, uint32_t(sizeof(kPsConvexCollide)) },
    // P9.14c: the diffuse twin takes the SAME 14-argument pack as the diffuse
    // primitives kernel -- no writer struct, since its output is the per-particle
    // one-way list reached through the particle system itself.
    { "ps_convexDiffuseCollisionLaunch", kPsPrimDiffuseCollide, uint32_t(sizeof(kPsPrimDiffuseCollide)) },
    { "ps_meshCollisonLaunch", kPsMeshCollide, uint32_t(sizeof(kPsMeshCollide)) },
    // gpunarrowphase particleSystemHFMidPhaseCG.cu:262 (P9.11 particle-vs-heightfield)
    { "ps_heightfieldCollisonLaunch", kPsHfCollide, uint32_t(sizeof(kPsHfCollide)) },
    { "ps_sdfMeshCollisonLaunch", kPsSdfCollide, uint32_t(sizeof(kPsSdfCollide)) },
    // gpunarrowphase femClothPrimitives.cu:2310 (P9.34c, the SDF CLOTH contact gen)
    { "cloth_sdfMeshContactGenLaunch", kClothSdfContactGen, uint32_t(sizeof(kClothSdfContactGen)) },
    // gpunarrowphase softbodySoftbodyMidPhase.cu:1121 (P9.35c, the SDF softbody midphase)
    { "sb_sdfMeshMidphaseGeneratePairsLaunch", kSbSdfMidphase, uint32_t(sizeof(kSbSdfMidphase)) },
    // gpucommon radixSortImpl.cu:39 / :53 — the PLAIN radix twins (P6.4b-1 BDA);
    // same {8,4} pack as the WithoutCount twins (numKeys deref'd on-device).
    { "radixSortMultiBlockLaunch", kRadixDescPlain, uint32_t(sizeof(kRadixDescPlain)) },
    { "radixSortMultiCalculateRanksLaunch", kRadixDescPlain, uint32_t(sizeof(kRadixDescPlain)) },
    // gpusimulationcontroller/gpunarrowphase (P6.4b-1 PBD contact sort/organize)
    { "ps_reorderPrimitiveContactsLaunch", kPsReorderContacts, uint32_t(sizeof(kPsReorderContacts)) },
    { "ps_findStartEndParticleFirstLaunch", kPsFindStartEnd1, uint32_t(sizeof(kPsFindStartEnd1)) },
    { "ps_findStartEndParticleSecondLaunch", kPsFindStartEnd2, uint32_t(sizeof(kPsFindStartEnd2)) },
    // gpusimulationcontroller (P6.4b-2 PBD particle-side contact solve)
    { "ps_contactPrepareLaunch", kPsContactPrepare, uint32_t(sizeof(kPsContactPrepare)) },
    // PhysX 5.12: the PC mass-splitting pre-count, launched before the particle solve.
    { "ps_queryPCContactReferenceCountLaunch", kPsQueryPCRefCount, uint32_t(sizeof(kPsQueryPCRefCount)) },
    { "ps_solvePCOutputParticleDeltaVLaunch", kPsSolvePCParticle, uint32_t(sizeof(kPsSolvePCParticle)) },
    { "ps_accumulateDeltaVParticleLaunch", kPsAccumulateDeltaVParticle, uint32_t(sizeof(kPsAccumulateDeltaVParticle)) },
    // gpusimulationcontroller (P9.48a: the FEM twins of the three rows above)
    { "ps_findStartEndFEMFirstLaunch", kPsFindStartEndFem1, uint32_t(sizeof(kPsFindStartEndFem1)) },
    { "ps_findStartEndFEMSecondLaunch", kPsFindStartEndFem2, uint32_t(sizeof(kPsFindStartEndFem2)) },
    { "ps_accumulateFEMParticleDeltaVLaunch", kPsAccumulateFemParticle, uint32_t(sizeof(kPsAccumulateFemParticle)) },
    // gpusimulationcontroller rigidDeltaAccum.cu (P9.44 deformable/particle -> rigid coupling)
    { "accumulateDeltaVRigidFirstLaunch", kAccumRigidFirst, uint32_t(sizeof(kAccumRigidFirst)) },
    { "accumulateDeltaVRigidSecondLaunch", kAccumRigidSecond, uint32_t(sizeof(kAccumRigidSecond)) },
    // gpusimulationcontroller (P6.6 PBD particle TGS step / finalize)
    { "ps_stepParticlesLaunch", kPsStepParticles, uint32_t(sizeof(kPsStepParticles)) },
    // P9.44: the RIGID-side kernel takes the particle solve's 96-byte pack
    // (PxgParticleSystemCore.cpp solvePrimitiveCollisionForRigids).  Its 5.6.1 TGS twin
    // shared the pack; 5.12 folded it into this kernel, so its row is gone.
    { "ps_solvePCOutputRigidDeltaVLaunch", kPsSolvePCParticle, uint32_t(sizeof(kPsSolvePCParticle)) },
    { "ps_finalizeParticlesLaunch", kPsFinalizeParticles, uint32_t(sizeof(kPsFinalizeParticles)) },
    // gpucommon radixSortImpl.cu:69 / :81 — the WithoutCount radix twins (P6.2 BDA)
    { "radixSortMultiBlockLaunchWithoutCount", kRadixDescNoCount, uint32_t(sizeof(kRadixDescNoCount)) },
    { "radixSortMultiCalculateRanksLaunchWithoutCount", kRadixDescNoCount, uint32_t(sizeof(kRadixDescNoCount)) },
    // gpucommon particle contact-sort kernels (P6.1 BDA)
    // radixSortImpl.cu:187 / :139 — the twin rank-indexed gathers share the pack.
    { "radixSortDoubleCopy", kRadixDoubleCopy, uint32_t(sizeof(kRadixDoubleCopy)) },
    { "radixSortDoubleCopyHigh32Bits", kRadixDoubleCopy, uint32_t(sizeof(kRadixDoubleCopy)) },
    // MemCopyBalanced.cu:88 — clampMaxValue(PxU32* value, const PxU32 maxValue) -> {8,4}
    { "clampMaxValue", kPtrU32, uint32_t(sizeof(kPtrU32)) },
    // FEM (softbody + cloth) contact-sort kernels (P8.20 BDA).  These three were in
    // the manifest all along, pointing at the Phase-1 binding harness; with no ABI
    // row the shim refused every engine launch and PxgSoftBodyCore/PxgFEMClothCore
    // logged "fail to launch kernel!!" and stepped on.
    // radixSortImpl.cu:119 / :163 — the single rank-indexed gathers share the pack.
    { "radixSortCopyHigh32Bits", kRadixCopy, uint32_t(sizeof(kRadixCopy)) },
    { "radixSortCopy", kRadixCopy, uint32_t(sizeof(kRadixCopy)) },
    // radixSortImpl.cu:237 / :218 -- the AGGREGATE-aware gathers (P9.79).  These
    // do NOT share kRadixCopy: their numKeys is a PxU32 BY VALUE, not a
    // `const PxU32*` device pointer, so the fourth argument is 4 bytes and not 8.
    // radixSortCopyBits2 carries a fifth, `const bool lowBit` -- ONE byte, which
    // lands at offset 28 and pads the blob to 32.  Both are launched only from
    // PxgGpuNarrowphaseCore::computeRigidsToShapes(), which
    // PxgSimulationController.cpp:805 calls under `mEnableDirectGPUAPI`.
    { "radixSortCopy2", kRadixCopy2, uint32_t(sizeof(kRadixCopy2)) },
    { "radixSortCopyBits2", kRadixCopyBits2, uint32_t(sizeof(kRadixCopyBits2)) },
    // updateBodiesAndShapes.cu:999 / :1019 / :1037 -- the direct-API rigid
    // getters (P9.79).  One pack for all three
    // (PxgSimulationCore::getRigidDynamicData, PxgSimulationCore.cpp:2755):
    //   (void* data, const PxRigidDynamicGPUIndex*, const PxgBodySim*, PxU32)
    // Only the element WIDTH of `data` differs between them (7 floats for the
    // pose, 3 for a velocity), and that lives in the kernel body, not the pack.
    { "getRigidDynamicGlobalPose", kRigidGet, uint32_t(sizeof(kRigidGet)) },
    { "getRigidDynamicLinearVelocity", kRigidGet, uint32_t(sizeof(kRigidGet)) },
    { "getRigidDynamicAngularVelocity", kRigidGet, uint32_t(sizeof(kRigidGet)) },
    // updateBodiesAndShapes.cu:1063 / :1086 -- the acceleration getters (P9.93),
    // live only under eENABLE_BODY_ACCELERATIONS
    // (PxgSimulationCore::getRigidDynamicData, PxgSimulationCore.cpp:2806 / :2827).
    { "getRigidDynamicLinearAcceleration", kRigidGetAccel, uint32_t(sizeof(kRigidGetAccel)) },
    { "getRigidDynamicAngularAcceleration", kRigidGetAccel, uint32_t(sizeof(kRigidGetAccel)) },
    // 5.12: the per-step acceleration computation (end of PxgSimulationCore::update)
    // and the previous-velocity snapshot (PxgSimulationController::updateBodies).
    { "computeRigidBodyAccelerations", kRigidComputeAccel, uint32_t(sizeof(kRigidComputeAccel)) },
    { "copyRigidBodyVelocitiesToPrevious", kRigidCopyPrevVel, uint32_t(sizeof(kRigidCopyPrevVel)) },
    // 5.12: the OmniPVD late-attach force / torque snapshot
    // (PxgSimulationCore::ovdSnapshotRigidDynamicForces): kRigidGet's pack.
    { "getRigidDynamicForce", kRigidGet, uint32_t(sizeof(kRigidGet)) },
    { "getRigidDynamicTorque", kRigidGet, uint32_t(sizeof(kRigidGet)) },
    // updateBodiesAndShapes.cu:1108 / :1179 / :1204 / :1229 / :1253 -- the five
    // setters (P9.93; PxgSimulationCore::setRigidDynamicData, :2968-3043).
    { "setRigidDynamicGlobalPose", kRigidSetPose, uint32_t(sizeof(kRigidSetPose)) },
    { "setRigidDynamicLinearVelocity", kRigidSetVel, uint32_t(sizeof(kRigidSetVel)) },
    { "setRigidDynamicAngularVelocity", kRigidSetVel, uint32_t(sizeof(kRigidSetVel)) },
    { "setRigidDynamicForce", kRigidSetForce, uint32_t(sizeof(kRigidSetForce)) },
    { "setRigidDynamicTorque", kRigidSetForce, uint32_t(sizeof(kRigidSetForce)) },
    // updateBodiesAndShapes.cu:1344 / :1367 -- the D6 joint force/torque getters
    // (P9.79), two instantiations of one template, so one pack
    // (PxgSimulationCore::getD6JointData, PxgSimulationCore.cpp:3098).  Note the
    // PxU32 nbElements SITS BETWEEN two device pointers, so the pointer that
    // follows it is padded from 20 to 24; getting that wrong hands the kernel a
    // wild constraintWriteBackBuffer.
    { "getD6JointForces", kD6JointGet, uint32_t(sizeof(kD6JointGet)) },
    { "getD6JointTorques", kD6JointGet, uint32_t(sizeof(kD6JointGet)) },
    // convexMeshMidphase.cu:1236 -- PxDirectGPUAPI::evaluateSDFDistances
    // (PxgGpuNarrowphaseCore::evaluateSDFDistances, PxgNarrowphaseCore.cpp:8899-8942),
    // first launched by PXG_SCENE=sdfquery (P9.95).  hostPtrMask 0: all four buffers
    // are the caller's device allocations.
    { "evaluatePointDistancesSDFBatch", kSdfPointDist, uint32_t(sizeof(kSdfPointDist)) },
    // MemCopyBalanced.cu:95 — clampMaxValues(three PxU32*, const PxU32) -> {8,8,8,4}
    { "clampMaxValues", kClampMaxValues, uint32_t(sizeof(kClampMaxValues)) },
    // convexMeshMidphase.cu:378 — the rigid convex-vs-trimesh midphase (P8.27).
    { "midphaseGeneratePairs", kCvxTriMidphase, uint32_t(sizeof(kCvxTriMidphase)) },
    // convexHFMidphase.cu:350 -- convexHeightFieldMidphase has the SAME fifteen
    // arguments as midphaseGeneratePairs above, parameter for parameter, so it
    // shares that row rather than duplicating it (P9.51a).
    { "convexHeightFieldMidphase", kCvxTriMidphase, uint32_t(sizeof(kCvxTriMidphase)) },
    // pairManagement.cu:150 — the empty-manifold stamp (P8.35).
    { "initializeManifolds", kInitManifolds, uint32_t(sizeof(kInitManifolds)) },
    // pairManagement.cu:45-145 — the contact-manager removal chain (P8.37).
    { "removeContactManagers_Stage1", kPairMgmt, uint32_t(sizeof(kPairMgmt)) },
    { "removeContactManagers_Stage2", kPairMgmt, uint32_t(sizeof(kPairMgmt)) },
    { "removeContactManagers_Stage3", kPairMgmt, uint32_t(sizeof(kPairMgmt)) },
    { "removeContactManagers_Stage4", kPairMgmt, uint32_t(sizeof(kPairMgmt)) },
    { "removeContactManagers_Stage5", kPairMgmt, uint32_t(sizeof(kPairMgmt)) },
    { "removeContactManagers_Stage5_CvxTri", kPairMgmt, uint32_t(sizeof(kPairMgmt)) },
};

inline size_t abiAlign(size_t size)
{
    // Largest power of two that divides the size (capped at 16) — the natural
    // alignment of a tightly-packed scalar aggregate; matches paramAlign() in
    // PxgVulkanCudaContext.cpp so the void** blob layout equals the sized one.
    if (size == 0) return 1;
    if (size % 16 == 0) return 16;
    if (size % 8 == 0)  return 8;
    if (size % 4 == 0)  return 4;
    if (size % 2 == 0)  return 2;
    return 1;
}

} // anonymous namespace

const PxgKernelAbiRow* pxgFindKernelAbi(const char* cudaName)
{
    if (!cudaName)
        return nullptr;
    for (const PxgKernelAbiRow& row : kRows)
        if (std::strcmp(row.cudaName, cudaName) == 0)
            return &row;
    return nullptr;
}

uint32_t pxgKernelAbiPushSize(const PxgKernelAbiRow& row)
{
    size_t offset = 0;
    size_t maxAlign = 1;
    for (uint32_t i = 0; i < row.argCount; ++i)
    {
        const size_t a = abiAlign(row.argSizes[i]);
        if (a > maxAlign)
            maxAlign = a;
        offset = (offset + (a - 1)) & ~(a - 1);
        offset += row.argSizes[i];
    }
    offset = (offset + (maxAlign - 1)) & ~(maxAlign - 1);
    return uint32_t(offset);
}

} // namespace gpuslang
} // namespace physx
