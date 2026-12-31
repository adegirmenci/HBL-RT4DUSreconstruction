// System includes
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>

// CUDA runtime
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

extern "C"
cudaError_t discretizePoints(const float4 *dev_points, float4 *dev_discPoints, int4 *dev_pointIdx, const int nPoints, const float3 mapRes, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims);

extern "C"
cudaError_t addObsToVolume(const int4 *dev_pointIdx, int *dev_volume, const int nPoints, const cudaExtent gridDims);

extern "C"
cudaError_t fillConvHullGPU(int *dev_volume, const float4 *dev_hullPlanes, const int nFacets, const float tol, const cudaExtent gridDims);

extern "C"
cudaError_t interpolateVolume(int *dev_volume, const cudaExtent gridDims, int *outIterations);

extern "C"
cudaError_t interpolateVolumeWithScratch(int *dev_volume, int *dev_scratch, int *dev_flag, const cudaExtent gridDims, int *outIterations);

extern "C"
cudaError_t checkNegOnes(int *dev_volume, const cudaExtent gridDims, int *flag);

/**
 * Discretizes a given set of 3D ultrasound observation points into voxel indices.
 */
__global__ void discretizePoints_kernel(const float4 *points, float4 *discPoints, int4 *pointIdx, const int nPoints, const float3 mapRes, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) { return; }

    float4 point = points[idx];
    int4 newIdx;

    int ix = (int)roundf((point.x - gridMin.x) / (gridMax.x - gridMin.x) * (float)gridDims.width);
    int iy = (int)roundf((point.y - gridMin.y) / (gridMax.y - gridMin.y) * (float)gridDims.height);
    int iz = (int)roundf((point.z - gridMin.z) / (gridMax.z - gridMin.z) * (float)gridDims.depth);

    newIdx.x = min(max(ix, 0), (int)gridDims.width - 1);
    newIdx.y = min(max(iy, 0), (int)gridDims.height - 1);
    newIdx.z = min(max(iz, 0), (int)gridDims.depth - 1);
    newIdx.w = (int)roundf(point.w);

    pointIdx[idx] = newIdx;

    if (discPoints != NULL) {
        float4 newLoc;
        newLoc.x = newIdx.x * mapRes.x + gridMin.x;
        newLoc.y = newIdx.y * mapRes.y + gridMin.y;
        newLoc.z = newIdx.z * mapRes.z + gridMin.z;
        newLoc.w = roundf(point.w);
        discPoints[idx] = newLoc;
    }
}

/**
 * Assigns discretized points to their voxel indices. Resolves collisions using atomicMax.
 */
__global__ void addObsToVolume_kernel(const int4 *pointIdx, int *volume, const int nPoints, const cudaExtent gridDims)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) { return; }

    int4 point = pointIdx[idx];
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    int linearIdx = (int)(gridDims.width * gridDims.height) * point.z + (int)gridDims.width * point.y + point.x;

    if (linearIdx >= 0 && linearIdx < nVoxels) {
        atomicMax(&volume[linearIdx], point.w);
    }
}

/**
 * Marks empty voxels (-1) outside the 3D convex hull as -2 using facet half-space equations.
 * Each float4 in hullPlanes stores (nx, ny, nz, offset) with outward-facing unit normals from QHull.
 * A point is inside the hull iff nx*x + ny*y + nz*z + offset < tol for all facets.
 */
__global__ void fillConvHull_kernel(int *dev_volume, const float4 *hullPlanes, const int nFacets, const float tol, const cudaExtent gridDims)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (idx >= nVoxels) { return; }

    // Observed voxels are already inside the hull; only test empty voxels (-1).
    if (dev_volume[idx] != -1) { return; }

    int wh = (int)(gridDims.width * gridDims.height);
    int z = idx / wh;
    int rem = idx - z * wh;
    int y = rem / (int)gridDims.width;
    int x = rem - y * (int)gridDims.width;

    float fx = (float)x;
    float fy = (float)y;
    float fz = (float)z;

    for (int f = 0; f < nFacets; ++f) {
        float4 p = hullPlanes[f];
        float dist = p.x * fx + p.y * fy + p.z * fz + p.w;
        if (!(dist < tol)) {
            dev_volume[idx] = -2;
            return;
        }
    }
}

/**
 * Double-buffered 6-neighbor marching interpolation pass with fused convergence flag.
 * Sets *remainingFlag = 1 if any interior voxel remains unfilled (-1) after this pass.
 */
__global__ void interpolate_doublebuf_kernel(const int *volIn, int *volOut, const cudaExtent gridDims, int *remainingFlag)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (idx >= nVoxels) { return; }

    int pixVal = volIn[idx];
    if (pixVal != -1) {
        volOut[idx] = pixVal;
        return;
    }

    int w = (int)gridDims.width;
    int h = (int)gridDims.height;
    int d = (int)gridDims.depth;
    int wh = w * h;

    int z = idx / wh;
    int rem = idx - z * wh;
    int y = rem / w;
    int x = rem - y * w;

    int sum = 0;
    int div = 0;
    int nOutOfHull = 0;
    int nValidBounds = 0;

    if (x + 1 < w) {
        nValidBounds++;
        int v = volIn[idx + 1];
        if (v >= 0) { sum += v; div++; } else if (v == -2) { nOutOfHull++; }
    }
    if (x - 1 >= 0) {
        nValidBounds++;
        int v = volIn[idx - 1];
        if (v >= 0) { sum += v; div++; } else if (v == -2) { nOutOfHull++; }
    }
    if (y + 1 < h) {
        nValidBounds++;
        int v = volIn[idx + w];
        if (v >= 0) { sum += v; div++; } else if (v == -2) { nOutOfHull++; }
    }
    if (y - 1 >= 0) {
        nValidBounds++;
        int v = volIn[idx - w];
        if (v >= 0) { sum += v; div++; } else if (v == -2) { nOutOfHull++; }
    }
    if (z + 1 < d) {
        nValidBounds++;
        int v = volIn[idx + wh];
        if (v >= 0) { sum += v; div++; } else if (v == -2) { nOutOfHull++; }
    }
    if (z - 1 >= 0) {
        nValidBounds++;
        int v = volIn[idx - wh];
        if (v >= 0) { sum += v; div++; } else if (v == -2) { nOutOfHull++; }
    }

    if (div > 0) {
        volOut[idx] = (int)((float)sum / (float)div);
    } else if (nValidBounds == 0 || nOutOfHull == nValidBounds) {
        // Completely isolated inside -2 boundary
        volOut[idx] = 0;
    } else {
        volOut[idx] = -1;
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 9)
        unsigned int active = __activemask();
        if ((threadIdx.x & 31) == (__ffs(active) - 1)) {
            atomicExch(remainingFlag, 1);
        }
#else
        atomicExch(remainingFlag, 1);
#endif
    }
}

__global__ void checkNegOnes_kernel(const int *dev_volume, const cudaExtent gridDims, int *flag)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (idx >= nVoxels) { return; }

    if (dev_volume[idx] == -1) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 9)
        unsigned int active = __activemask();
        if ((threadIdx.x & 31) == (__ffs(active) - 1)) {
            atomicExch(flag, 1);
        }
#else
        atomicExch(flag, 1);
#endif
    }
}

extern "C"
cudaError_t discretizePoints(const float4 *dev_points, float4 *dev_discPoints, int4 *dev_pointIdx, const int nPoints, const float3 mapRes, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims)
{
    if (nPoints <= 0) { return cudaSuccess; }
    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, discretizePoints_kernel, 0, nPoints);
    int gridSize = (nPoints + blockSize - 1) / blockSize;

    discretizePoints_kernel<<<gridSize, blockSize>>>(dev_points, dev_discPoints, dev_pointIdx, nPoints, mapRes, gridMin, gridMax, gridDims);
    return cudaGetLastError();
}

extern "C"
cudaError_t addObsToVolume(const int4 *dev_pointIdx, int *dev_volume, const int nPoints, const cudaExtent gridDims)
{
    if (nPoints <= 0) { return cudaSuccess; }
    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, addObsToVolume_kernel, 0, nPoints);
    int gridSize = (nPoints + blockSize - 1) / blockSize;

    addObsToVolume_kernel<<<gridSize, blockSize>>>(dev_pointIdx, dev_volume, nPoints, gridDims);
    return cudaGetLastError();
}

extern "C"
cudaError_t fillConvHullGPU(int *dev_volume, const float4 *dev_hullPlanes, const int nFacets, const float tol, const cudaExtent gridDims)
{
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (nVoxels <= 0 || nFacets <= 0) { return cudaSuccess; }
    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, fillConvHull_kernel, 0, nVoxels);
    int gridSize = (nVoxels + blockSize - 1) / blockSize;

    fillConvHull_kernel<<<gridSize, blockSize>>>(dev_volume, dev_hullPlanes, nFacets, tol, gridDims);
    return cudaGetLastError();
}

extern "C"
cudaError_t interpolateVolumeWithScratch(int *dev_volume, int *dev_scratch, int *dev_flag, const cudaExtent gridDims, int *outIterations)
{
    cudaError_t cudaStatus = cudaSuccess;
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (nVoxels <= 0) {
        if (outIterations != NULL) { *outIterations = 0; }
        return cudaSuccess;
    }
    if (dev_volume == NULL || dev_scratch == NULL || dev_flag == NULL) {
        return cudaErrorInvalidValue;
    }

    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, interpolate_doublebuf_kernel, 0, nVoxels);
    int gridSize = (nVoxels + blockSize - 1) / blockSize;

    int *volIn = dev_volume;
    int *volOut = dev_scratch;

    int h_flag = 1;
    int nLoops = 0;
    const int kMaxLoops = 1000;

    // Run marching passes until all interior voxels (-1) are filled
    while ((h_flag > 0) && (nLoops < kMaxLoops)) {
        cudaStatus = cudaMemset(dev_flag, 0, sizeof(int));
        if (cudaStatus != cudaSuccess) { break; }

        interpolate_doublebuf_kernel<<<gridSize, blockSize>>>(volIn, volOut, gridDims, dev_flag);
        cudaStatus = cudaGetLastError();
        if (cudaStatus != cudaSuccess) { break; }

        cudaStatus = cudaMemcpy(&h_flag, dev_flag, sizeof(int), cudaMemcpyDeviceToHost);
        if (cudaStatus != cudaSuccess) { break; }

        int *tmp = volIn;
        volIn = volOut;
        volOut = tmp;
        nLoops++;
    }

    // Ensure final result resides in dev_volume
    if (cudaStatus == cudaSuccess && volIn != dev_volume) {
        cudaStatus = cudaMemcpy(dev_volume, volIn, (size_t)nVoxels * sizeof(int), cudaMemcpyDeviceToDevice);
    }

    if (outIterations != NULL) {
        *outIterations = nLoops;
    }
    return cudaStatus;
}

extern "C"
cudaError_t interpolateVolume(int *dev_volume, const cudaExtent gridDims, int *outIterations)
{
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (nVoxels <= 0) {
        if (outIterations != NULL) { *outIterations = 0; }
        return cudaSuccess;
    }

    int *dev_flag = NULL;
    int *dev_scratch = NULL;
    cudaError_t cudaStatus = cudaMalloc((void**)&dev_flag, sizeof(int));
    if (cudaStatus != cudaSuccess) { return cudaStatus; }

    cudaStatus = cudaMalloc((void**)&dev_scratch, (size_t)nVoxels * sizeof(int));
    if (cudaStatus != cudaSuccess) {
        cudaFree(dev_flag);
        return cudaStatus;
    }

    cudaStatus = interpolateVolumeWithScratch(dev_volume, dev_scratch, dev_flag, gridDims, outIterations);

    cudaFree(dev_scratch);
    cudaFree(dev_flag);
    return cudaStatus;
}

extern "C"
cudaError_t checkNegOnes(int *dev_volume, const cudaExtent gridDims, int *flag)
{
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, checkNegOnes_kernel, 0, nVoxels);
    int gridSize = (nVoxels + blockSize - 1) / blockSize;

    checkNegOnes_kernel<<<gridSize, blockSize>>>(dev_volume, gridDims, flag);
    return cudaGetLastError();
}

// Single-pass beam-aligned elevation-Gaussian gather kernel.
// Projects each 3D output voxel into each slice's local transducer frame,
// performs mask-aware bilinear sampling on 2D ultrasound pixels, and accumulates
// an elevation-Gaussian (and optional temporal) weighted average bounded by
// bracketing slices.
//
// Pose convention for dev_invPoses (nSlices x 12 floats, row-major 3x4 per slice):
//   row 0 (m[0..3])  -> lx = row * pixSize      (axial depth along beam, mm)
//   row 1 (m[4..7])  -> ly = elevation offset   (out-of-plane distance, mm)
//   row 2 (m[8..11]) -> lz = halfW - col*pixSize (lateral coordinate, mm)
__global__ void anisoGaussGather_kernel(
    const unsigned char *__restrict__ dev_slices,
    const unsigned char *__restrict__ dev_mask,
    const float4 *__restrict__ dev_invPoses4,
    const float *__restrict__ dev_sliceWeights,
    const int nSlices,
    const int roiW,
    const int roiH,
    const float invPixSize,
    const float halfW,
    const float invTwoSigma2,
    const float maxElevDist,
    const float bracketTolMm,
    const float3 gridMin,
    const float3 voxStep,
    const cudaExtent gridDims,
    unsigned char *__restrict__ dev_outVol)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int width = (int)gridDims.width;
    int height = (int)gridDims.height;
    int depth = (int)gridDims.depth;
    int nVoxels = width * height * depth;
    if (idx >= nVoxels) { return; }

    int wh = width * height;
    int iz = idx / wh;
    int rem = idx - iz * wh;
    int iy = rem / width;
    int ix = rem - iy * width;

    float wx = gridMin.x + (float)ix * voxStep.x;
    float wy = gridMin.y + (float)iy * voxStep.y;
    float wz = gridMin.z + (float)iz * voxStep.z;

    float sumVal = 0.0f;
    float sumW = 0.0f;
    bool hasPos = false;
    bool hasNeg = false;
    const size_t sliceStride = (size_t)roiW * (size_t)roiH;

    for (int s = 0; s < nSlices; ++s) {
        float wt = (dev_sliceWeights != nullptr) ? dev_sliceWeights[s] : 1.0f;
        if (wt < 0.02f) { continue; }

        float4 row1 = dev_invPoses4[s * 3 + 1];
        float ly = row1.x * wx + row1.y * wy + row1.z * wz + row1.w;
        float absLy = fabsf(ly);
        if (absLy > maxElevDist) { continue; }

        float4 row0 = dev_invPoses4[s * 3 + 0];
        float4 row2 = dev_invPoses4[s * 3 + 2];
        float lx = row0.x * wx + row0.y * wy + row0.z * wz + row0.w;
        float lz = row2.x * wx + row2.y * wy + row2.z * wz + row2.w;

        float rf = lx * invPixSize;
        float cf = (halfW - lz) * invPixSize;
        int ri = (int)floorf(rf + 0.5f);
        int ci = (int)floorf(cf + 0.5f);
        if (ri < 0 || ri >= roiH || ci < 0 || ci >= roiW) { continue; }
        if (dev_mask[ri * roiW + ci] == 0) { continue; }

        int r0 = (int)floorf(rf);
        int c0 = (int)floorf(cf);
        float dr = rf - (float)r0;
        float dc = cf - (float)c0;
        int r1 = (r0 + 1 < roiH) ? (r0 + 1) : (roiH - 1);
        int c1 = (c0 + 1 < roiW) ? (c0 + 1) : (roiW - 1);
        if (r0 < 0) { r0 = 0; dr = 0.0f; }
        if (c0 < 0) { c0 = 0; dc = 0.0f; }
        if (r0 >= roiH) { r0 = roiH - 1; dr = 0.0f; }
        if (c0 >= roiW) { c0 = roiW - 1; dc = 0.0f; }

        int idx00 = r0 * roiW + c0;
        int idx01 = r0 * roiW + c1;
        int idx10 = r1 * roiW + c0;
        int idx11 = r1 * roiW + c1;

        // Mask-aware normalized bilinear interpolation prevents zero/background bleed at sector edges
        float w00 = (dev_mask[idx00] != 0) ? ((1.0f - dc) * (1.0f - dr)) : 0.0f;
        float w01 = (dev_mask[idx01] != 0) ? (dc * (1.0f - dr)) : 0.0f;
        float w10 = (dev_mask[idx10] != 0) ? ((1.0f - dc) * dr) : 0.0f;
        float w11 = (dev_mask[idx11] != 0) ? (dc * dr) : 0.0f;
        float wBil = w00 + w01 + w10 + w11;
        if (wBil <= 1e-6f) { continue; }

        if (ly >= -bracketTolMm) { hasPos = true; }
        if (ly <=  bracketTolMm) { hasNeg = true; }

        const unsigned char *img = dev_slices + (size_t)s * sliceStride;
        float val = (w00 * (float)img[idx00] + w01 * (float)img[idx01]
                   + w10 * (float)img[idx10] + w11 * (float)img[idx11]) / wBil;

        float w = __expf(-ly * ly * invTwoSigma2) * wt;
        sumVal += w * val;
        sumW += w;
    }

    if (hasPos && hasNeg && sumW > 1e-6f) {
        float out = sumVal / sumW;
        if (out < 0.0f) { out = 0.0f; }
        if (out > 255.0f) { out = 255.0f; }
        dev_outVol[idx] = (unsigned char)(out + 0.5f);
    } else {
        dev_outVol[idx] = 0;
    }
}

extern "C"
cudaError_t reconstructSpatiotemporalGaussGather(
    const unsigned char *dev_slices,
    const unsigned char *dev_mask,
    const float *dev_invPoses,
    const float *dev_sliceWeights,
    const int nSlices,
    const int roiW,
    const int roiH,
    const float pixSize,
    const float sigmaElMm,
    const float3 gridMin,
    const float3 gridMax,
    const cudaExtent gridDims,
    unsigned char *dev_outVol)
{
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (nVoxels <= 0 || nSlices <= 0 || roiW <= 0 || roiH <= 0 || pixSize <= 0.0f || sigmaElMm <= 0.0f) {
        return cudaErrorInvalidValue;
    }
    if (dev_slices == nullptr || dev_mask == nullptr || dev_invPoses == nullptr || dev_outVol == nullptr) {
        return cudaErrorInvalidValue;
    }
    if ((((uintptr_t)dev_invPoses) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }

    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, anisoGaussGather_kernel, 0, nVoxels);
    int gridSize = (nVoxels + blockSize - 1) / blockSize;

    float invPixSize = 1.0f / pixSize;
    float halfW = (roiW * 0.5f) * pixSize;
    float invTwoSigma2 = 0.5f / (sigmaElMm * sigmaElMm);
    float maxElevDist = 3.5f * sigmaElMm;
    const float bracketTolMm = 0.6f;
    float3 voxStep = make_float3(
        (gridMax.x - gridMin.x) / (float)gridDims.width,
        (gridMax.y - gridMin.y) / (float)gridDims.height,
        (gridMax.z - gridMin.z) / (float)gridDims.depth);

    anisoGaussGather_kernel<<<gridSize, blockSize>>>(
        dev_slices, dev_mask, reinterpret_cast<const float4*>(dev_invPoses), dev_sliceWeights, nSlices,
        roiW, roiH, invPixSize, halfW, invTwoSigma2, maxElevDist, bracketTolMm,
        gridMin, voxStep, gridDims, dev_outVol);
    return cudaGetLastError();
}

extern "C"
cudaError_t reconstructAnisoGaussGather(
    const unsigned char *dev_slices,
    const unsigned char *dev_mask,
    const float *dev_invPoses,
    const int nSlices,
    const int roiW,
    const int roiH,
    const float pixSize,
    const float sigmaElMm,
    const float3 gridMin,
    const float3 gridMax,
    const cudaExtent gridDims,
    unsigned char *dev_outVol)
{
    return reconstructSpatiotemporalGaussGather(
        dev_slices, dev_mask, dev_invPoses, nullptr, nSlices,
        roiW, roiH, pixSize, sigmaElMm, gridMin, gridMax, gridDims, dev_outVol);
}

// Separable normalized masked 2D Gaussian pre-filter across batched ultrasound ROI slices.
// Pass 1 (horizontal): blurs (img * mask) and mask weights independently into float buffers.
static constexpr int kMaxCachedGaussRadius = 64;

__global__ void maskedBlurHoriz_kernel(
    const unsigned char *__restrict__ dev_inSlices,
    const unsigned char *__restrict__ dev_mask,
    const int nSlices,
    const int roiW,
    const int roiH,
    const int radius,
    const float invTwoSigma2,
    float *__restrict__ dev_tmpNum,
    float *__restrict__ dev_tmpDen)
{
    __shared__ float sWeights[kMaxCachedGaussRadius + 1];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int blockThreads = blockDim.x * blockDim.y;
    int maxCached = (radius <= kMaxCachedGaussRadius) ? radius : kMaxCachedGaussRadius;
    for (int i = tid; i <= maxCached; i += blockThreads) {
        sWeights[i] = __expf(-(float)(i * i) * invTwoSigma2);
    }
    __syncthreads();

    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (c >= roiW || r >= roiH || s >= nSlices) { return; }

    size_t sliceStride = (size_t)roiW * (size_t)roiH;
    const unsigned char *img = dev_inSlices + (size_t)s * sliceStride;
    size_t outIdx = (size_t)s * sliceStride + (size_t)r * (size_t)roiW + (size_t)c;

    float sumN = 0.0f;
    float sumD = 0.0f;
    int rowBase = r * roiW;
    for (int dc = -radius; dc <= radius; ++dc) {
        int cc = c + dc;
        if (cc < 0 || cc >= roiW) { continue; }
        if (dev_mask[rowBase + cc] == 0) { continue; }
        int ad = (dc < 0) ? -dc : dc;
        float w = (ad <= kMaxCachedGaussRadius) ? sWeights[ad] : __expf(-(float)(ad * ad) * invTwoSigma2);
        sumN += w * (float)img[rowBase + cc];
        sumD += w;
    }
    dev_tmpNum[outIdx] = sumN;
    dev_tmpDen[outIdx] = sumD;
}

// Pass 2 (vertical): completes normalized masked 2D Gaussian blur and writes uint8 ROI slices.
__global__ void maskedBlurVert_kernel(
    const float *__restrict__ dev_tmpNum,
    const float *__restrict__ dev_tmpDen,
    const unsigned char *__restrict__ dev_mask,
    const int nSlices,
    const int roiW,
    const int roiH,
    const int radius,
    const float invTwoSigma2,
    unsigned char *__restrict__ dev_outSlices)
{
    __shared__ float sWeights[kMaxCachedGaussRadius + 1];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int blockThreads = blockDim.x * blockDim.y;
    int maxCached = (radius <= kMaxCachedGaussRadius) ? radius : kMaxCachedGaussRadius;
    for (int i = tid; i <= maxCached; i += blockThreads) {
        sWeights[i] = __expf(-(float)(i * i) * invTwoSigma2);
    }
    __syncthreads();

    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (c >= roiW || r >= roiH || s >= nSlices) { return; }

    size_t sliceStride = (size_t)roiW * (size_t)roiH;
    size_t outIdx = (size_t)s * sliceStride + (size_t)r * (size_t)roiW + (size_t)c;
    if (dev_mask[r * roiW + c] == 0) {
        dev_outSlices[outIdx] = 0;
        return;
    }

    const float *numSlice = dev_tmpNum + (size_t)s * sliceStride;
    const float *denSlice = dev_tmpDen + (size_t)s * sliceStride;
    float sumN = 0.0f;
    float sumD = 0.0f;
    for (int dr = -radius; dr <= radius; ++dr) {
        int rr = r + dr;
        if (rr < 0 || rr >= roiH) { continue; }
        int ad = (dr < 0) ? -dr : dr;
        float w = (ad <= kMaxCachedGaussRadius) ? sWeights[ad] : __expf(-(float)(ad * ad) * invTwoSigma2);
        size_t idx = (size_t)rr * (size_t)roiW + (size_t)c;
        sumN += w * numSlice[idx];
        sumD += w * denSlice[idx];
    }

    float out = (sumD > 1e-6f) ? (sumN / sumD) : 0.0f;
    if (out < 0.0f) { out = 0.0f; }
    if (out > 255.0f) { out = 255.0f; }
    dev_outSlices[outIdx] = (unsigned char)(out + 0.5f);
}

extern "C"
cudaError_t maskedBlurSlices2D(
    const unsigned char *dev_inSlices,
    const unsigned char *dev_mask,
    const int nSlices,
    const int roiW,
    const int roiH,
    const float pixSize,
    const float sigmaInMm,
    float *dev_tmpNum,
    float *dev_tmpDen,
    unsigned char *dev_outSlices)
{
    if (nSlices <= 0 || roiW <= 0 || roiH <= 0 || pixSize <= 0.0f) {
        return cudaErrorInvalidValue;
    }
    if (dev_inSlices == nullptr || dev_mask == nullptr || dev_outSlices == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (sigmaInMm <= 0.0f) {
        if (dev_outSlices == dev_inSlices) { return cudaSuccess; }
        return cudaMemcpy(dev_outSlices, dev_inSlices, (size_t)nSlices * (size_t)roiW * (size_t)roiH, cudaMemcpyDeviceToDevice);
    }
    if (dev_tmpNum == nullptr || dev_tmpDen == nullptr) {
        return cudaErrorInvalidValue;
    }
    float sigmaPx = sigmaInMm / pixSize;
    int radius = (int)ceilf(3.0f * sigmaPx);
    if (radius < 1) { radius = 1; }
    float invTwoSigma2 = 0.5f / (sigmaPx * sigmaPx);

    dim3 block(16, 16, 1);
    dim3 grid((roiW + block.x - 1) / block.x, (roiH + block.y - 1) / block.y, nSlices);
    maskedBlurHoriz_kernel<<<grid, block>>>(
        dev_inSlices, dev_mask, nSlices, roiW, roiH, radius, invTwoSigma2, dev_tmpNum, dev_tmpDen);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { return err; }

    maskedBlurVert_kernel<<<grid, block>>>(
        dev_tmpNum, dev_tmpDen, dev_mask, nSlices, roiW, roiH, radius, invTwoSigma2, dev_outSlices);
    return cudaGetLastError();
}
