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

// P8.38 — polyClip + addContacts (convexTriangle.cuh:918-1058) on a 32-lane
// virtual warp.
//
// The oracle is an INDEPENDENT transcription: a scalar C++ simulation of the same
// warp algorithm, with the shuffles as array reads and the ballots as explicit
// loops over 32 lanes.  It shares the maths with the shader but not the shape, so
// a mistake in the virtual-warp machinery — a missing barrier, a ballot over the
// wrong predicate, a shuffle off by one lane — shows up as a disagreement.
//
// Suite (ctest filter "polyClip"):
//   polyClipCases — the three exit paths, plus rejection, degeneracy and the
//                   coincident-polygon case the early-outs exist for, and the 5.13
//                   minSep bound at each of the three addContacts call sites.

#include "pxgTestFramework.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
using namespace pxgtest;

const uint32_t LANES = 32u;
const uint32_t MAX_CONTACTS = 32u;
const float MAXF = 3.4028234663852886e+38f;

struct V3
{
    float x, y, z;
};
V3 mk(float x, float y, float z) { return V3{ x, y, z }; }
V3 sub(V3 a, V3 b) { return mk(a.x - b.x, a.y - b.y, a.z - b.z); }
V3 add3(V3 a, V3 b) { return mk(a.x + b.x, a.y + b.y, a.z + b.z); }
V3 scl(V3 a, float s) { return mk(a.x * s, a.y * s, a.z * s); }
float dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross3(V3 a, V3 b)
{
    return mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

uint32_t popc(uint32_t v)
{
    uint32_t n = 0;
    while (v) { n += v & 1u; v >>= 1; }
    return n;
}
uint32_t lowestIndex(uint32_t v)
{
    uint32_t i = 0;
    while (!((v >> i) & 1u)) ++i;
    return i;
}

const uint32_t ANY_COUNT = 0xffffffffu;

struct ClipInput
{
    float plane0[4];
    float plane1[4];
    V3 axis;
    float minSep;        // 5.13; frame() sets -MAXF, which drops nothing
    float maxSep;
    float separation;    // input of the pcMinSeparation read-out only
    uint32_t expectAdded; // hand-derived count of added contacts, or ANY_COUNT
    bool looseNan;       // a NaN made by arithmetic: compare NaN-ness, not its bits
    uint32_t nbVerts0;
    uint32_t initContacts;
    V3 v0[LANES];
    V3 v1[LANES];
};

// ---------------------------------------------------------------------------
// the oracle: addContacts (convexTriangle.cuh, 5.13 :906) over 32 explicit lanes
// ---------------------------------------------------------------------------
// gMinSepVariant replays wrong minSep handling, which cases 15-24 must tell apart from
// the CUDA: bits 1/2/4 = call site 0/1/2 ignores minSep (all three: 5.12), 8 = a contact AT
// minSep is dropped, 16 = the non-inverted test `sep >= minSep`, which drops a NaN.
int gMinSepVariant = 0;

void refAddContacts(uint32_t site, uint32_t flags, const V3* pos, const float* sep, float minSep, float maxSep,
                    float* contacts, uint32_t& nbContacts)
{
    uint32_t ballot = 0;
    for (uint32_t l = 0; l < LANES; ++l)
    {
        // both tests are inverted, so NaN counts as inside
        bool below = sep[l] < minSep;
        if (gMinSepVariant & (1 << site)) below = false;
        if (gMinSepVariant & 8) below = sep[l] <= minSep;
        if (gMinSepVariant & 16) below = !(sep[l] >= minSep);
        if (!(sep[l] > maxSep) && !below)
            ballot |= 1u << l;
    }
    flags &= ballot;

    uint32_t addMask = 0;
    for (uint32_t l = 0; l < LANES; ++l)
    {
        const uint32_t index = popc(flags & ((1u << l) - 1u)) + nbContacts;
        const bool add = ((flags >> l) & 1u) && index < MAX_CONTACTS;
        if (add)
        {
            contacts[4 * index + 0] = pos[l].x;
            contacts[4 * index + 1] = pos[l].y;
            contacts[4 * index + 2] = pos[l].z;
            contacts[4 * index + 3] = sep[l];
            addMask |= 1u << l;
        }
    }
    nbContacts += popc(addMask);
}

// convexTriangleContactGen's lower bound (5.13 :1792-1797).  PxMax(a, b) = a > b ? a : b.
float refMinSeparation(float separation, float contactDist, const V3 t[3])
{
    auto pxMax = [](float a, float b) { return a > b ? a : b; };
    const float maxVertexDistSq = pxMax(pxMax(dot3(t[0], t[0]), dot3(t[1], t[1])), dot3(t[2], t[2]));
    return separation - 0.1f * contactDist - 1e-5f * pxMax(1.0f, std::sqrt(maxVertexDistSq));
}

// 5.12 dnom0-fix coverage: edge-edge lanes flagged for a contact whose separation
// came from the Gram/Cramer branch (|dnom0| <= 1e-4), finite and accepted.
uint32_t gGramAccepted = 0;

// exitPath: 0 = returned at !any(out1), 1 = at !any(out0), 2 = ran the edge loop
uint32_t refPolyClip(const ClipInput& in, float* contacts, uint32_t& exitPath)
{
    exitPath = 2;
    const V3 n0 = mk(in.plane0[0], in.plane0[1], in.plane0[2]);
    const V3 n1 = mk(in.plane1[0], in.plane1[1], in.plane1[2]);
    const uint32_t nbVerts0 = in.nbVerts0;

    const float dnom0 = dot3(n1, in.axis);
    const float dnom1 = dot3(n0, in.axis);

    float s0[LANES], s1[LANES];
    for (uint32_t l = 0; l < LANES; ++l)
    {
        const float t0 = dot3(in.v0[l], n1) + in.plane1[3];
        const float t1 = dot3(in.v1[l], n0) + in.plane0[3];
        s0[l] = ((t0 > in.maxSep) || (dnom0 == 0.0f)) ? MAXF : -t0 / dnom0;
        s1[l] = ((t1 > in.maxSep) || (dnom1 == 0.0f)) ? MAXF : t1 / dnom1;
    }

    uint32_t nbContacts = in.initContacts;

    V3 e0[LANES], e0planeN[LANES];
    float e0planeD[LANES];
    for (uint32_t l = 0; l < LANES; ++l)
    {
        e0[l] = sub(in.v0[(l + 1 == nbVerts0) ? 0 : (l + 1) % LANES], in.v0[l]);
        e0planeN[l] = cross3(e0[l], in.axis);
        e0planeD[l] = dot3(e0planeN[l], in.v0[l]);
    }

    uint32_t in1[LANES] = {}, out1[LANES] = {};
    for (uint32_t l = 0; l < LANES; ++l)
    {
        for (uint32_t j = 0, bj = 1; j < 3; ++j, bj <<= 1)
        {
            const float t = dot3(in.v1[j], e0planeN[l]) - e0planeD[l];
            in1[l] |= (t < 0.0f ? bj : 0u);
            out1[l] |= (t > 0.0f ? bj : 0u);
        }
        if (l >= nbVerts0) { in1[l] = 0; out1[l] = 0; }
    }

    uint32_t b = 0xffffffffu, anyOut1 = 0;
    for (uint32_t l = 0; l < LANES; ++l) { b &= ~out1[l]; anyOut1 |= out1[l]; }

    {
        V3 pos[LANES];
        for (uint32_t l = 0; l < LANES; ++l) pos[l] = sub(in.v1[l], scl(in.axis, s1[l]));
        refAddContacts(0u, b & 7u, pos, s1, in.minSep, in.maxSep, contacts, nbContacts);
    }

    if (anyOut1 == 0)
    {
        exitPath = 0;
        return nbContacts;
    }

    uint32_t e1cross[LANES];
    for (uint32_t l = 0; l < LANES; ++l)
    {
        const uint32_t i1 = in1[l] | (in1[l] << 3);
        const uint32_t o1 = out1[l] | (out1[l] << 3);
        e1cross[l] = ((i1 & (o1 >> 1)) | ((i1 >> 1) & o1)) & 7u;
    }

    V3 e1planeN[LANES];
    float e1planeD[LANES];
    for (uint32_t l = 0; l < LANES; ++l)
    {
        const V3 e1 = sub(in.v1[(l + 1 == 3) ? 0 : (l + 1) % LANES], in.v1[l]);
        e1planeN[l] = cross3(in.axis, e1);
        e1planeD[l] = dot3(e1planeN[l], in.v1[l]);
    }

    uint32_t in0[LANES] = {}, out0[LANES] = {};
    for (uint32_t j = 0; j < nbVerts0; ++j)
    {
        uint32_t inB = 0, outB = 0;
        for (uint32_t l = 0; l < LANES; ++l)
        {
            const float t = dot3(in.v0[j], e1planeN[l]) - e1planeD[l];
            if (t < 0.0f) inB |= 1u << l;
            if (t > 0.0f) outB |= 1u << l;
        }
        in0[j] = inB;
        out0[j] = outB;
    }

    uint32_t anyOut0 = 0, notOut0Ballot = 0;
    for (uint32_t l = 0; l < LANES; ++l)
    {
        in0[l] &= 7u;
        out0[l] &= 7u;
        anyOut0 |= out0[l];
        if (out0[l] == 0) notOut0Ballot |= 1u << l;
    }

    refAddContacts(1u, notOut0Ballot & ((1u << nbVerts0) - 1u), in.v0, s0, in.minSep, in.maxSep, contacts, nbContacts);

    if (anyOut0 == 0)
    {
        exitPath = 1;
        return nbContacts;
    }

    uint32_t c[LANES], a = 0;
    for (uint32_t l = 0; l < LANES; ++l)
    {
        const uint32_t nxt = (l + 1 == nbVerts0) ? 0 : (l + 1) % LANES;
        const uint32_t e0cross = (in0[l] & out0[nxt]) | (in0[nxt] & out0[l]);
        c[l] = e0cross & e1cross[l];
        a |= c[l];
    }

    for (; a != 0; a &= (a - 1))
    {
        const uint32_t index = lowestIndex(a);
        const uint32_t lowBit = a & (0u - a);
        const V3 m = e1planeN[index];
        const V3 triVert0 = in.v1[index];

        V3 pos[LANES];
        float sep[LANES];
        uint32_t flags = 0;
        for (uint32_t l = 0; l < LANES; ++l)
        {
            const float denom = dot3(m, e0[l]);
            const float lambda = dot3(sub(triVert0, in.v0[l]), m) / denom;
            pos[l] = add3(in.v0[l], scl(e0[l], lambda));
            // 5.12 convexTriangle.cuh :1080-1103: t / dnom0 for |dnom0| > 1e-4, else
            // the Gram/Cramer separation in the basis {e1, axis}, with e1 the
            // triangle edge of lane `index` (shuffle(FULL_MASK, e1, index))
            const V3 d = sub(pos[l], triVert0);
            if (std::fabs(dnom0) > 1.0e-4f)
            {
                const float t = -dot3(d, n1);
                sep[l] = (denom == 0.0f) ? MAXF : t / dnom0;
            }
            else
            {
                const V3 e1s = sub(in.v1[(index + 1 == 3) ? 0 : (index + 1) % LANES], in.v1[index]);
                const float e1MagnSqr = dot3(e1s, e1s);
                const float mMagnSqr = dot3(m, m);
                const float sepTmp = -((e1MagnSqr * dot3(d, in.axis)) - (dot3(in.axis, e1s) * dot3(d, e1s))) / mMagnSqr;
                sep[l] = ((denom == 0.0f) || ((mMagnSqr / e1MagnSqr) < 1.0e-12f)) ? MAXF : sepTmp;
                if ((c[l] & lowBit) && sep[l] < MAXF && !(sep[l] > in.maxSep)) ++gGramAccepted;
            }
            if (c[l] & lowBit) flags |= 1u << l;
        }
        refAddContacts(2u, flags, pos, sep, in.minSep, in.maxSep, contacts, nbContacts);
    }

    return nbContacts;
}

// ---------------------------------------------------------------------------
// scene builders
// ---------------------------------------------------------------------------
struct PolyClipPush
{
    uint64_t input, output;
    uint32_t numPairs, pad;
};

// THE TWO WINDINGS ARE OPPOSITE, and getting one wrong turns the whole clipper
// inside out silently — the first attempt here had both backwards and every case
// came out with zero contacts through the edge-edge path instead of three through
// the early-out.  polyClip classifies with `t < 0 -> inside`, and it builds the
// two edge-plane normals with the operands SWAPPED: poly0 uses cross(e0, axis) and
// the triangle uses cross(axis, e1).  So with axis = +z, poly0 must be wound
// counter-clockwise and the triangle CLOCKWISE for both normals to point outward.
//
// PADDING LANES GET DISTINCT VALUES, and that is not cosmetic.  The first version
// of this fixture filled every lane past the end with vertex 0, which is also the
// wrap target of `tI + 1 == nbVerts0 ? 0 : tI + 1` — so a mutant that dropped the
// wrap entirely read the padding and got the right answer anyway, and so did a
// shader that indexed the staging array past the end.  Distinct padding makes both
// visible.  It cannot change the true result: lanes past nbVerts0 have in1/out1
// forced to zero, are never assigned in0/out0, and are masked out of the second
// addContacts by (1 << nbVerts0) - 1.
void ngon(ClipInput& ci, uint32_t n, float radius, float cx, float cy)
{
    ci.nbVerts0 = n;
    for (uint32_t i = 0; i < LANES; ++i)
    {
        if (i >= n)
        {
            ci.v0[i] = mk(1000.0f + float(i), -1000.0f - float(i), 3.0f + float(i));
            continue;
        }
        const float ang = 6.28318530718f * float(i) / float(n);   // CCW
        ci.v0[i] = mk(cx + radius * std::cos(ang), cy + radius * std::sin(ang), 0.0f);
    }
}

// Takes the triangle counter-clockwise and stores it clockwise, so the call sites
// read naturally.
void triangle(ClipInput& ci, V3 a, V3 b, V3 c)
{
    for (uint32_t i = 0; i < LANES; ++i)
        ci.v1[i] = (i == 0) ? a : (i == 1) ? c : (i == 2) ? b
                                             : mk(-2000.0f - float(i), 2000.0f + float(i), -4.0f - float(i));
}

// poly0 in z = 0 with normal +z, the triangle at z = -depth with normal -z, and
// the separating axis +z.  Then s0 and s1 both come out as -depth.
void frame(ClipInput& ci, float depth, float maxSep)
{
    ci.plane0[0] = 0.0f; ci.plane0[1] = 0.0f; ci.plane0[2] = 1.0f; ci.plane0[3] = 0.0f;
    ci.plane1[0] = 0.0f; ci.plane1[1] = 0.0f; ci.plane1[2] = -1.0f; ci.plane1[3] = -depth;
    ci.axis = mk(0.0f, 0.0f, 1.0f);
    ci.minSep = -MAXF;
    ci.maxSep = maxSep;
    ci.separation = 0.0f;
    ci.expectAdded = ANY_COUNT;
    ci.looseNan = false;
    ci.initContacts = 0;
}

void packInput(const ClipInput& ci, std::vector<float>& dst)
{
    const size_t base = dst.size();
    dst.resize(base + 1088 / 4, 0.0f);
    float* p = dst.data() + base;
    std::memcpy(p + 0, ci.plane0, 16);
    std::memcpy(p + 4, ci.plane1, 16);
    p[8] = ci.axis.x; p[9] = ci.axis.y; p[10] = ci.axis.z; p[11] = ci.maxSep;
    uint32_t counts[4] = { ci.nbVerts0, ci.initContacts, 0u, 0u };
    std::memcpy(&counts[3], &ci.minSep, 4);
    std::memcpy(p + 12, counts, 16);
    for (uint32_t i = 0; i < LANES; ++i)
    {
        p[16 + 4 * i + 0] = ci.v0[i].x; p[16 + 4 * i + 1] = ci.v0[i].y; p[16 + 4 * i + 2] = ci.v0[i].z;
        p[144 + 4 * i + 0] = ci.v1[i].x; p[144 + 4 * i + 1] = ci.v1[i].y; p[144 + 4 * i + 2] = ci.v1[i].z;
    }
    p[144 + 3] = ci.separation;
}

// poly0 from four explicit corners, padding distinct as in ngon().
void quad(ClipInput& ci, V3 a, V3 b, V3 c, V3 d)
{
    ci.nbVerts0 = 4;
    const V3 q[4] = { a, b, c, d };
    for (uint32_t i = 0; i < LANES; ++i)
        ci.v0[i] = (i < 4) ? q[i] : mk(1000.0f + float(i), -1000.0f - float(i), 3.0f + float(i));
}

PXG_TEST(polyClipCases)
{
    PxgSlangComputeDevice* dev = testDevice();

    std::vector<ClipInput> cases;
    std::vector<const char*> names;

    {   // 1: triangle wholly inside a big quad -> 3 contacts, first early-out
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ngon(ci, 4, 2.0f, 0.0f, 0.0f);
        triangle(ci, mk(-0.3f, -0.3f, -0.02f), mk(0.4f, -0.2f, -0.02f), mk(0.0f, 0.5f, -0.02f));
        cases.push_back(ci); names.push_back("triangle inside quad");
    }
    {   // 2: quad wholly inside a big triangle -> 4 contacts, second early-out
        ClipInput ci{}; frame(ci, 0.01f, 0.05f);
        ngon(ci, 4, 0.2f, 0.0f, 0.0f);
        triangle(ci, mk(-3.0f, -2.0f, -0.01f), mk(3.0f, -2.0f, -0.01f), mk(0.0f, 3.0f, -0.01f));
        cases.push_back(ci); names.push_back("quad inside triangle");
    }
    {   // 3: partial overlap -> the edge-edge loop runs
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ngon(ci, 4, 1.0f, 0.0f, 0.0f);
        triangle(ci, mk(0.5f, -0.4f, -0.02f), mk(2.5f, 0.0f, -0.02f), mk(0.5f, 0.6f, -0.02f));
        cases.push_back(ci); names.push_back("partial overlap, quad");
    }
    {   // 4: partial overlap against an octagon (nbVerts0 = 8)
        ClipInput ci{}; frame(ci, 0.03f, 0.05f);
        ngon(ci, 8, 1.0f, 0.0f, 0.0f);
        triangle(ci, mk(0.3f, -0.7f, -0.03f), mk(2.0f, 0.2f, -0.03f), mk(0.2f, 0.9f, -0.03f));
        cases.push_back(ci); names.push_back("partial overlap, octagon");
    }
    {   // 5: the same overlap, but SEPARATED rather than penetrating and by more
        //    than maxSep, so every contact is rejected by the addContacts ballot
        //    and the count stays 0.  A negative depth puts the triangle above the
        //    face: penetration makes sep more negative and is always accepted, so
        //    only a positive separation can exercise the rejection.
        ClipInput ci{}; frame(ci, -0.5f, 0.05f);
        ngon(ci, 4, 1.0f, 0.0f, 0.0f);
        triangle(ci, mk(0.5f, -0.4f, 0.5f), mk(2.5f, 0.0f, 0.5f), mk(0.5f, 0.6f, 0.5f));
        cases.push_back(ci); names.push_back("separated beyond maxSep");
    }
    {   // 6: axis in the triangle's plane -> dnom0 == 0, the PX_MAX_F32 branch
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ci.axis = mk(1.0f, 0.0f, 0.0f);
        ngon(ci, 4, 1.0f, 0.0f, 0.0f);
        triangle(ci, mk(-0.3f, -0.3f, -0.02f), mk(0.4f, -0.2f, -0.02f), mk(0.0f, 0.5f, -0.02f));
        cases.push_back(ci); names.push_back("axis in plane1 (dnom0 == 0)");
    }
    {   // 7: coincident polygons — poly0 IS the triangle.  This is the case the
        //    early-outs exist for (convexTriangle.cuh:911): without them the same
        //    points come out more than once.
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        const V3 a = mk(-0.5f, -0.5f, 0.0f), bb = mk(0.5f, -0.5f, 0.0f), cc = mk(0.0f, 0.5f, 0.0f);
        ci.nbVerts0 = 3;
        for (uint32_t i = 0; i < LANES; ++i)   // poly0 CCW, padding distinct
            ci.v0[i] = (i == 0) ? a : (i == 1) ? bb : (i == 2) ? cc
                                    : mk(1000.0f + float(i), -1000.0f - float(i), 3.0f + float(i));
        triangle(ci, a, bb, cc);               // the same triangle, stored CW
        cases.push_back(ci); names.push_back("coincident polygons");
    }
    {   // 8: a non-zero initContacts, so the exclusive scan starts off-zero
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ngon(ci, 5, 1.0f, 0.1f, -0.1f);
        triangle(ci, mk(0.4f, -0.5f, -0.02f), mk(2.0f, 0.1f, -0.02f), mk(0.3f, 0.8f, -0.02f));
        ci.initContacts = 7;
        cases.push_back(ci); names.push_back("initContacts = 7");
    }

    {   // 9: a 31-gon wholly inside a big triangle with a non-zero base, so the
        //    second addContacts runs past NUM_TMP_CONTACTS_PER_PAIR.  5 + 31 = 36
        //    candidates for 32 slots: four are dropped, and `nbContacts` must count
        //    only the ones that were actually written.  (31 and not 32: with
        //    nbVerts0 == 32 the CUDA's own `(1 << nbVerts0) - 1` shifts by the full
        //    word width, which is undefined in C++ and in SPIR-V alike.  That is an
        //    upstream landmine, not something this port can fix, and deliberately
        //    not pinned by a test whose expected value would be a guess.)
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ngon(ci, 31, 0.2f, 0.0f, 0.0f);
        triangle(ci, mk(-3.0f, -2.0f, -0.02f), mk(3.0f, -2.0f, -0.02f), mk(0.0f, 3.0f, -0.02f));
        ci.initContacts = 5;
        cases.push_back(ci); names.push_back("31-gon, capacity overflow");
    }
    {   // 10: a triangle vertex EXACTLY on a poly0 edge.  The header comment at
        //     convexTriangle.cuh:910 calls this out ("including on an edge"), and it
        //     is the only case that separates `t < 0` from `t <= 0`.  The quad's
        //     right edge is the segment x = 1, and the triangle's first vertex sits
        //     on it at (1, 0) — exact in binary floating point, so the dot product
        //     lands on zero rather than near it.
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ci.nbVerts0 = 4;
        const V3 q[4] = { mk(1.0f, -1.0f, 0.0f), mk(1.0f, 1.0f, 0.0f),
                          mk(-1.0f, 1.0f, 0.0f), mk(-1.0f, -1.0f, 0.0f) };
        for (uint32_t i = 0; i < LANES; ++i)
            ci.v0[i] = (i < 4) ? q[i] : mk(1000.0f + float(i), -1000.0f - float(i), 3.0f + float(i));
        //     One more vertex has to stick OUT, or the pair leaves at the first
        //     early-out and the in/out classification of the boundary vertex never
        //     reaches e1cross, where it is what actually matters.
        triangle(ci, mk(1.0f, 0.0f, -0.02f), mk(2.0f, 0.5f, -0.02f), mk(0.5f, -0.5f, -0.02f));
        cases.push_back(ci); names.push_back("triangle vertex on a poly0 edge");
    }
    {   // 11: a NaN vertex.  addContacts tests `!(sep > maxSep)` rather than
        //     `sep <= maxSep` and the CUDA comment at :920 says why — "Inverting
        //     test covers us for nans".  The two spellings differ ONLY when sep is
        //     NaN, and with finite geometry every path that could produce one is
        //     already guarded to PX_MAX_F32, so a NaN has to come in through the
        //     vertices.  Contacts are compared bitwise, so a NaN that both sides
        //     produce identically counts as agreement.
        ClipInput ci{}; frame(ci, 0.02f, 0.05f);
        ngon(ci, 4, 1.0f, 0.0f, 0.0f);
        ci.v0[2] = mk(ci.v0[2].x, ci.v0[2].y, std::nanf(""));
        triangle(ci, mk(-3.0f, -2.0f, -0.02f), mk(3.0f, -2.0f, -0.02f), mk(0.0f, 3.0f, -0.02f));
        cases.push_back(ci); names.push_back("NaN vertex");
    }

    // 12/13: the 5.10+ dnom0 fix.  The triangle stands almost upright in the
    //        plane y = 0.1 + k*z, so its normal is (0, 1, -k)/|.| and dnom0 =
    //        n1.axis is about -k: 5e-5 (below the 1e-4 switch, where 5.6.1's
    //        t / dnom0 blew up) and exactly 0 (the old PX_MAX_F32 arm).  Seen
    //        along +z the triangle is a thin sliver across the quad, so the quad's
    //        x = +-1 edges cross the triangle's long edges and the edge-edge loop
    //        takes the Gram/Cramer separation.  Case 14 keeps k = 2e-4, just ABOVE
    //        the switch, where the plane formula still applies.
    for (const float k : { 5.0e-5f, 0.0f, 2.0e-4f })
    {
        ClipInput ci{}; frame(ci, 0.0f, 4.0f);
        ngon(ci, 4, 1.4142135f, 0.0f, 0.0f);   // the square with corners at (+-1, +-1)
        const V3 a = mk(-3.0f, 0.1f - k * 0.5f, -0.5f), b = mk(3.0f, 0.1f + k * 0.25f, 0.25f),
                 cc = mk(0.5f, 0.1f + k * 0.75f, 0.75f);
        triangle(ci, a, b, cc);
        V3 n = cross3(sub(b, a), sub(cc, a));
        const float len = std::sqrt(dot3(n, n));
        n = mk(n.x / len, n.y / len, n.z / len);
        ci.plane1[0] = n.x; ci.plane1[1] = n.y; ci.plane1[2] = n.z; ci.plane1[3] = -dot3(n, a);
        cases.push_back(ci);
        names.push_back(k == 0.0f ? "upright triangle, dnom0 == 0"
                        : (k < 1.0e-4f ? "upright triangle, |dnom0| < 1e-4" : "upright triangle, |dnom0| > 1e-4"));
    }

    // 15-24: THE 5.13 minSep BOUND, `!(sep < minSep)` in addContacts.  The separations
    //        are exact in binary floating point, so "just below" is one ulp.
    const float below = std::nextafter(-0.25f, -1.0f);
    const float nan = std::nanf("");
    {   // 15: call site 0, the triangle's vertices.  plane0 is z = 0 and the axis +z, so
        //     s1 is the vertex's z: one above minSep, one exactly at it, one an ulp below.
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        ngon(ci, 4, 2.0f, 0.0f, 0.0f);
        triangle(ci, mk(-0.3f, -0.3f, -0.25f), mk(0.4f, -0.2f, below), mk(0.0f, 0.5f, -0.02f));
        ci.minSep = -0.25f; ci.expectAdded = 2;
        cases.push_back(ci); names.push_back("5.13 minSep, triangle vertices");
    }
    {   // 16: the same with a NaN vertex height: NaN < minSep is false, so it stays
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        ngon(ci, 4, 2.0f, 0.0f, 0.0f);
        triangle(ci, mk(-0.3f, -0.3f, nan), mk(0.4f, -0.2f, below), mk(0.0f, 0.5f, -0.02f));
        ci.minSep = -0.25f; ci.expectAdded = 2; ci.looseNan = true;
        cases.push_back(ci); names.push_back("5.13 minSep, NaN triangle vertex");
    }
    {   // 17: call site 1, the convex polygon's vertices.  The triangle lies in z = 0
        //     with normal -z, so s0 is minus the vertex's z.
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        quad(ci, mk(0.2f, -0.2f, 0.25f), mk(0.2f, 0.2f, -below), mk(-0.2f, 0.2f, 0.02f), mk(-0.2f, -0.2f, 1.0f));
        triangle(ci, mk(-3.0f, -2.0f, 0.0f), mk(3.0f, -2.0f, 0.0f), mk(0.0f, 3.0f, 0.0f));
        ci.minSep = -0.25f; ci.expectAdded = 2;
        cases.push_back(ci); names.push_back("5.13 minSep, convex vertices");
    }
    {   // 18: the same with a NaN vertex height.  A third contact comes from call site 0:
        //     the NaN also voids the two quad edge planes at that vertex (NaN * 0 in the
        //     cross product), and the triangle's apex is inside the two that remain.
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        quad(ci, mk(0.2f, -0.2f, 0.25f), mk(0.2f, 0.2f, -below), mk(-0.2f, 0.2f, nan), mk(-0.2f, -0.2f, 1.0f));
        triangle(ci, mk(-3.0f, -2.0f, 0.0f), mk(3.0f, -2.0f, 0.0f), mk(0.0f, 3.0f, 0.0f));
        ci.minSep = -0.25f; ci.expectAdded = 3; ci.looseNan = true;
        cases.push_back(ci); names.push_back("5.13 minSep, NaN convex vertex");
    }
    // 19-22: call site 2, the edge crossings.  The quad's edge x = 1 rises from z = 1/8
    //        at y = -1 to z = 5/8 at y = 1; the flat triangle crosses it at y = -1/2 and
    //        at y = 0, i.e. at lambda 1/4 and 1/2, with separations -1/4 and -3/8.  Two
    //        triangle vertices lie inside the quad and always add a contact at 0.
    //        plane0 stays z = 0, which only the vertex separations use.
    {
        const float minSeps[4] = { -0.375f, std::nextafter(-0.375f, 0.0f), -0.25f, std::nextafter(-0.25f, 0.0f) };
        const uint32_t added[4] = { 4, 3, 3, 2 };
        const char* nm[4] = { "5.13 minSep, both crossings kept", "5.13 minSep, deeper crossing an ulp below",
                              "5.13 minSep, shallower crossing at the bound", "5.13 minSep, both crossings dropped" };
        for (uint32_t k = 0; k < 4; ++k)
        {
            ClipInput ci{}; frame(ci, 0.0f, 0.05f);
            quad(ci, mk(1.0f, -1.0f, 0.125f), mk(1.0f, 1.0f, 0.625f), mk(-1.0f, 1.0f, 0.625f), mk(-1.0f, -1.0f, 0.125f));
            triangle(ci, mk(0.0f, -0.5f, 0.0f), mk(3.0f, -0.5f, 0.0f), mk(0.0f, 0.25f, 0.0f));
            ci.minSep = minSeps[k]; ci.expectAdded = added[k];
            cases.push_back(ci); names.push_back(nm[k]);
        }
    }
    {   // 23: a NaN separation at call site 2.  A NaN coordinate never gets this far (it
        //     is neither in nor out, so its edge does not cross), hence a plane1 normal
        //     whose products overflow: d.n1 = +inf - inf at both crossings, while dnom0
        //     stays -1.  Two inside vertices plus two NaN crossings.
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        quad(ci, mk(2.0f, -4.0f, 0.0f), mk(2.0f, 4.0f, 0.0f), mk(-2.0f, 4.0f, 0.0f), mk(-2.0f, -4.0f, 0.0f));
        triangle(ci, mk(0.0f, 0.0f, 0.0f), mk(8.0f, 8.0f, 0.0f), mk(0.0f, 1.0f, 0.0f));
        ci.plane1[0] = 3.0e38f; ci.plane1[1] = -3.0e38f;
        ci.minSep = -0.25f; ci.expectAdded = 4; ci.looseNan = true;
        cases.push_back(ci); names.push_back("5.13 minSep, NaN edge crossings");
    }
    {   // 24: dropped contacts leave no hole: the exclusive scan runs over the surviving
        //     lanes, on top of a non-zero base.  (Stored vertex 1 is the furthest one here,
        //     the arm of pcMinSeparation's maximum that no other case takes.)
        ClipInput ci{}; frame(ci, 0.0f, 0.05f);
        quad(ci, mk(0.2f, -0.2f, 1.0f), mk(0.2f, 0.2f, 0.03f), mk(-0.2f, 0.2f, 1.0f), mk(-0.2f, -0.2f, 0.02f));
        triangle(ci, mk(3.0f, -2.0f, 0.0f), mk(0.0f, 3.0f, 0.0f), mk(-3.5f, -2.0f, 0.0f));
        ci.minSep = -0.25f; ci.initContacts = 3; ci.expectAdded = 2;
        cases.push_back(ci); names.push_back("5.13 minSep, compaction");
    }

    const uint32_t numPairs = uint32_t(cases.size());
    for (uint32_t p = 0; p < numPairs; ++p) cases[p].separation = 0.31f - 0.077f * float(p);
    std::vector<float> input;
    for (const ClipInput& ci : cases) packInput(ci, input);
    std::vector<float> output(size_t(numPairs) * (528 / 4), -1.0f);

    PxgBufferHandle bIn = createBufferFrom(dev, input);
    PxgBufferHandle bOut = createBufferFrom(dev, output);

    PolyClipPush push{};
    push.input = dev->getBufferDeviceAddress(bIn);
    push.output = dev->getBufferDeviceAddress(bOut);
    push.numPairs = numPairs;

    {
        Kernel k("polyClipBda.spv", "polyClipLaunch", {}, sizeof(PolyClipPush));
        k.dispatch(numPairs, {}, push, 1u, 1u);
        dev->flush();
    }

    const auto got = downloadBuffer<float>(dev, bOut, output.size());

    gGramAccepted = 0;
    size_t bad = 0, pathsHit = 0, badBound = 0, badExpect = 0;
    uint32_t furthest = 0;           // bit k: vertex k is the furthest one; bit 3: all within 1
    uint32_t variantLost[5] = {};    // cases that tell minSep variant 1 << v from the CUDA
    bool sawEarly1 = false, sawEarly2 = false, sawEdgeLoop = false, sawEmpty = false;
    for (uint32_t p = 0; p < numPairs; ++p)
    {
        float refContacts[4 * MAX_CONTACTS];
        for (float& f : refContacts) f = 0.0f;
        uint32_t exitPath = 0;
        const uint32_t refN = refPolyClip(cases[p], refContacts, exitPath);
        if (std::getenv("PXG_POLYCLIP_DEBUG"))
            std::printf("  [dbg] %-28s exitPath=%u refN=%u (init=%u)\n",
                        names[p], exitPath, refN, cases[p].initContacts);
        if (exitPath == 0) sawEarly1 = true;
        else if (exitPath == 1) sawEarly2 = true;
        else sawEdgeLoop = true;

        const float* rec = got.data() + size_t(p) * (528 / 4);
        uint32_t gotN = 0;
        std::memcpy(&gotN, rec, 4);

        if (cases[p].expectAdded != ANY_COUNT && refN - cases[p].initContacts != cases[p].expectAdded)
        {
            ++badExpect;
            std::printf("  [%s] oracle added %u contacts, derived by hand %u\n",
                        names[p], refN - cases[p].initContacts, cases[p].expectAdded);
        }

        // the bound the engine cores hand to polyClip
        {
            const V3* t = cases[p].v1;
            const float want = refMinSeparation(cases[p].separation, cases[p].maxSep, t);
            if (std::memcmp(&rec[1], &want, 4) != 0 && !(std::isnan(rec[1]) && std::isnan(want)))
            {
                ++badBound;
                std::printf("  [%s] minSeparation got=%.9g ref=%.9g\n", names[p], rec[1], want);
            }
            const float d[3] = { dot3(t[0], t[0]), dot3(t[1], t[1]), dot3(t[2], t[2]) };
            for (uint32_t k = 0; k < 3; ++k)
                if (d[k] > 1.0f && d[k] > d[(k + 1) % 3] && d[k] > d[(k + 2) % 3]) furthest |= 1u << k;
            if (d[0] < 1.0f && d[1] < 1.0f && d[2] < 1.0f) furthest |= 8u;
        }

        for (uint32_t v = 0; v < 5; ++v)
        {
            float twin[4 * MAX_CONTACTS] = {};
            uint32_t path = 0;
            const uint32_t gram = gGramAccepted;
            gMinSepVariant = 1 << v;
            if (refPolyClip(cases[p], twin, path) != refN) ++variantLost[v];
            gMinSepVariant = 0;
            gGramAccepted = gram;
        }

        if (gotN != refN)
        {
            ++bad;
            std::printf("  [%s] nbContacts got=%u ref=%u\n", names[p], gotN, refN);
            continue;
        }
        if (refN == cases[p].initContacts) sawEmpty = true;

        for (uint32_t i = cases[p].initContacts; i < refN; ++i)
            for (uint32_t k = 0; k < 4; ++k)
            {
                const float g = rec[4 + 4 * i + k];
                const float e = refContacts[4 * i + k];
                // Bitwise, not ==: a NaN has to compare equal to the same NaN, and
                // the claim being made is bit-exactness anyway.
                uint32_t gb = 0, eb = 0;
                std::memcpy(&gb, &g, 4);
                std::memcpy(&eb, &e, 4);
                if (gb != eb && !(cases[p].looseNan && std::isnan(g) && std::isnan(e)))
                {
                    ++bad;
                    if (bad <= 8)
                        std::printf("  [%s] contact %u comp %u: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                                    names[p], i, k, g, gb, e, eb);
                }
            }
        ++pathsHit;
    }

    // Coverage: the three exits are what the tranche is about, so the oracle
    // reports which one it took and the fixture asserts all three are reached.
    // Without this a geometry mistake could quietly leave two paths untested.
    PXG_CHECK_MSG(sawEarly1, "some pair returns at !any(out1)");
    PXG_CHECK_MSG(sawEarly2, "some pair returns at !any(out0)");
    PXG_CHECK_MSG(sawEdgeLoop, "some pair runs the edge-edge loop");
    PXG_CHECK_MSG(sawEmpty, "some pair produces no contacts at all");
    PXG_CHECK_MSG(gGramAccepted > 0, "some edge-edge contact takes the 5.12 Gram/Cramer separation (|dnom0| <= 1e-4)");
    PXG_CHECK_MSG(badExpect == 0, "the oracle adds the hand-derived contact counts (%zu differ)", badExpect);
    PXG_CHECK_MSG(badBound == 0, "pcMinSeparation matches the CUDA bound (%zu mismatches)", badBound);
    PXG_CHECK_MSG(furthest == 15u, "each vertex and the floor of 1 decide the bound's margin (0x%x)", furthest);
    PXG_CHECK_MSG(variantLost[0] && variantLost[1] && variantLost[2],
                  "ignoring minSep is visible at each addContacts call site (%u/%u/%u)",
                  variantLost[0], variantLost[1], variantLost[2]);
    PXG_CHECK_MSG(variantLost[3] >= 3u, "dropping a contact at minSep is visible (%u)", variantLost[3]);
    PXG_CHECK_MSG(variantLost[4] >= 3u, "dropping a NaN separation is visible (%u)", variantLost[4]);
    PXG_CHECK_MSG(bad == 0, "polyClip matches the scalar oracle over %u pairs (%zu mismatches)",
                  numPairs, bad);
    PXG_CHECK_MSG(pathsHit == numPairs, "every pair compared (%zu/%u)", pathsHit, numPairs);
}

} // namespace
