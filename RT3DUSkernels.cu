// System includes
#include <stdlib.h>
#include <stdio.h>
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
        *remainingFlag = 1;
    }
}

__global__ void checkNegOnes_kernel(const int *dev_volume, const cudaExtent gridDims, int *flag)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (idx >= nVoxels) { return; }

    if (dev_volume[idx] == -1) {
        *flag = 1;
    }
}

extern "C"
cudaError_t discretizePoints(const float4 *dev_points, float4 *dev_discPoints, int4 *dev_pointIdx, const int nPoints, const float3 mapRes, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims)
{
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
    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, fillConvHull_kernel, 0, nVoxels);
    int gridSize = (nVoxels + blockSize - 1) / blockSize;

    fillConvHull_kernel<<<gridSize, blockSize>>>(dev_volume, dev_hullPlanes, nFacets, tol, gridDims);
    return cudaGetLastError();
}

extern "C"
cudaError_t interpolateVolume(int *dev_volume, const cudaExtent gridDims, int *outIterations)
{
    cudaError_t cudaStatus = cudaSuccess;
    int nVoxels = (int)(gridDims.width * gridDims.height * gridDims.depth);

    int blockSize = 256;
    int minGridSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, interpolate_doublebuf_kernel, 0, nVoxels);
    int gridSize = (nVoxels + blockSize - 1) / blockSize;

    int *dev_flag = NULL;
    int *dev_scratch = NULL;
    cudaStatus = cudaMalloc((void**)&dev_flag, sizeof(int));
    if (cudaStatus != cudaSuccess) { return cudaStatus; }

    cudaStatus = cudaMalloc((void**)&dev_scratch, (size_t)nVoxels * sizeof(int));
    if (cudaStatus != cudaSuccess) {
        cudaFree(dev_flag);
        return cudaStatus;
    }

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

    cudaFree(dev_scratch);
    cudaFree(dev_flag);

    if (outIterations != NULL) {
        *outIterations = nLoops;
    }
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
