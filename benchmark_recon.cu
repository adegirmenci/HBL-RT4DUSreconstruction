// Standalone zero-Qt / zero-OpenCV Table I benchmark for HBL-RT4DUSreconstruction.
// Compares the baseline CPU-hull pipeline against the GPU-accelerated pipeline.
//
// Build on Linux (Ubuntu 22.04 with nvidia-cuda-toolkit + libqhull-dev):
//   nvcc -O3 -std=c++14 benchmark_recon.cu RT3DUSkernels.cu -lqhull_r -o benchmark_recon
//
// Build on Windows (with CUDA + Qhull):
//   nvcc -O3 -arch=sm_35 benchmark_recon.cu RT3DUSkernels.cu -I<qhull_src> <qhullstatic_r.lib> -o benchmark_recon.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t _err = (call);                                                                 \
        if (_err != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, __LINE__, #call,           \
                    cudaGetErrorString(_err));                                                     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

extern "C" {
#include <libqhull_r/qhull_ra.h>
}

// Optimized kernels from RT3DUSkernels.cu
extern "C" {
cudaError_t discretizePoints(const float4 *dev_points, float4 *dev_discPoints, int4 *dev_pointIdx, const int nPoints, const float3 mapRes, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims);
cudaError_t addObsToVolume(const int4 *dev_pointIdx, int *dev_volume, const int nPoints, const cudaExtent gridDims);
cudaError_t fillConvHullGPU(int *dev_volume, const float4 *dev_hullPlanes, const int nFacets, const float tol, const cudaExtent gridDims);
cudaError_t interpolateVolume(int *dev_volume, const cudaExtent gridDims, int *outIterations);
cudaError_t checkNegOnes(int *dev_volume, const cudaExtent gridDims, int *flag);
cudaError_t reconstructAnisoGaussGather(const unsigned char *dev_slices, const unsigned char *dev_mask, const float *dev_invPoses, const int nSlices, const int roiW, const int roiH, const float pixSize, const float sigmaElMm, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims, unsigned char *dev_outVol);
cudaError_t reconstructSpatiotemporalGaussGather(const unsigned char *dev_slices, const unsigned char *dev_mask, const float *dev_invPoses, const float *dev_sliceWeights, const int nSlices, const int roiW, const int roiH, const float pixSize, const float sigmaElMm, const float3 gridMin, const float3 gridMax, const cudaExtent gridDims, unsigned char *dev_outVol);
cudaError_t maskedBlurSlices2D(const unsigned char *dev_inSlices, const unsigned char *dev_mask, const int nSlices, const int roiW, const int roiH, const float pixSize, const float sigmaInMm, float *dev_tmpNum, float *dev_tmpDen, unsigned char *dev_outSlices);
}

// Original in-place interpolate kernel (faithful reproduction of 2017 baseline, without stdout spam)
__global__ void orig_interpolate_kernel(int *dev_volume, const cudaExtent gridDims)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nPoints = (int)(gridDims.width * gridDims.height * gridDims.depth);
    if (idx >= nPoints) { return; }

    int pixVal = dev_volume[idx];
    if (pixVal != -1) { return; }

    int wh = (int)(gridDims.width * gridDims.height);
    int z = idx / wh;
    int y = (idx - z * wh) / (int)gridDims.width;
    int x = (idx - z * wh - y * (int)gridDims.width);

    int right = x + 1, left = x - 1, up = y + 1, down = y - 1, front = z + 1, back = z - 1;
    int rightLin = z * wh + y * (int)gridDims.width + right;
    int leftLin  = z * wh + y * (int)gridDims.width + left;
    int upLin    = z * wh + up * (int)gridDims.width + x;
    int downLin  = z * wh + down * (int)gridDims.width + x;
    int frontLin = front * wh + y * (int)gridDims.width + x;
    int backLin  = back * wh + y * (int)gridDims.width + x;

    int rPix = -3, lPix = -3, uPix = -3, dPix = -3, fPix = -3, bPix = -3;
    if ((right < (int)gridDims.width)  && (rightLin < nPoints)) { rPix = dev_volume[rightLin]; }
    if (left > -1)                                               { lPix = dev_volume[leftLin]; }
    if ((up < (int)gridDims.height)    && (upLin < nPoints))    { uPix = dev_volume[upLin]; }
    if (down > -1)                                               { dPix = dev_volume[downLin]; }
    if ((front < (int)gridDims.depth)  && (frontLin < nPoints)) { fPix = dev_volume[frontLin]; }
    if (back > -1)                                               { bPix = dev_volume[backLin]; }

    int sum = rPix + lPix + uPix + dPix + fPix + bPix;
    if (sum == -18) { dev_volume[idx] = 0; return; }
    if ((rPix == -1) && (lPix == -1) && (uPix == -1) && (dPix == -1) && (fPix == -1) && (bPix == -1)) { return; }
    if ((rPix == -2) && (lPix == -2) && (uPix == -2) && (dPix == -2) && (fPix == -2) && (bPix == -2)) { dev_volume[idx] = 0; return; }

    int div = 0;
    if (rPix < 0) { rPix = 0; } else { div++; }
    if (lPix < 0) { lPix = 0; } else { div++; }
    if (uPix < 0) { uPix = 0; } else { div++; }
    if (dPix < 0) { dPix = 0; } else { div++; }
    if (fPix < 0) { fPix = 0; } else { div++; }
    if (bPix < 0) { bPix = 0; } else { div++; }

    if (div < 1) { return; }
    dev_volume[idx] = (int)((rPix + lPix + uPix + dPix + fPix + bPix) / (float)div);
}

static int nextPow2(float a) {
    unsigned int v = (a < 1.0f) ? 1u : (unsigned int)ceilf(a);
    v--; v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16; v++;
    return (int)v;
}

struct Pt2 { int x, y; };
static long long cross2(const Pt2 &O, const Pt2 &A, const Pt2 &B) {
    return (long long)(A.x - O.x) * (B.y - O.y) - (long long)(A.y - O.y) * (B.x - O.x);
}

static std::vector<Pt2> convexHull2D(std::vector<Pt2> pts) {
    std::sort(pts.begin(), pts.end(), [](const Pt2 &a, const Pt2 &b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    std::vector<Pt2> h;
    for (size_t i = 0; i < pts.size(); ++i) {
        while (h.size() >= 2 && cross2(h[h.size() - 2], h[h.size() - 1], pts[i]) <= 0) h.pop_back();
        h.push_back(pts[i]);
    }
    size_t lower = h.size() + 1;
    for (int i = (int)pts.size() - 2; i >= 0; --i) {
        while (h.size() >= lower && cross2(h[h.size() - 2], h[h.size() - 1], pts[i]) <= 0) h.pop_back();
        h.push_back(pts[i]);
    }
    if (!h.empty()) h.pop_back();
    return h;
}

struct MaskData {
    int roiW = 0, roiH = 0;
    std::vector<uint8_t> data;
    std::vector<Pt2> hull2D;
    int activePixels = 0;
};

static bool loadMask(const std::string &path, MaskData &out) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to open mask: %s\n", path.c_str());
        return false;
    }
    int32_t hdr[6] = {0};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    out.roiW = hdr[4] + 1;
    out.roiH = hdr[5] + 1;
    out.data.resize((size_t)out.roiW * out.roiH);
    f.read(reinterpret_cast<char*>(out.data.data()), out.data.size());

    std::vector<Pt2> extremes;
    out.activePixels = 0;
    for (int r = 0; r < out.roiH; ++r) {
        int first = -1, last = -1;
        for (int c = 0; c < out.roiW; ++c) {
            if (out.data[(size_t)r * out.roiW + c]) {
                out.activePixels++;
                if (first < 0) first = c;
                last = c;
            }
        }
        if (first >= 0) {
            extremes.push_back({first, r});
            if (last != first) extremes.push_back({last, r});
        }
    }
    out.hull2D = convexHull2D(extremes);
    return true;
}

struct TimingResult {
    double discretizeMs = 0.0;
    double gridMs = 0.0;
    double qhullCpuMs = 0.0;
    double fillHullMs = 0.0;
    double interpMs = 0.0;
    double xferMs = 0.0;
    int interpIters = 0;
    int nFacets = 0;
    double totalMs() const { return discretizeMs + gridMs + qhullCpuMs + fillHullMs + interpMs + xferMs; }
};

struct SweepDataset {
    std::vector<float4> obs;
    std::vector<float3> hullSeeds;
    std::vector<uint8_t> sliceImages;
    std::vector<uint8_t> maskData;
    std::vector<float> invPoses;
    int nSlices = 0;
    int roiW = 0, roiH = 0;
    float pixSize = 0.0f;
    float3 bbMin, bbMax, res;
    cudaExtent dims;
};

struct GatherTimingResult {
    double kernelMs = 0.0;
    double xferMs = 0.0;
    double totalMs() const { return kernelMs + xferMs; }
};

static SweepDataset buildSyntheticSweep(
    const MaskData &mask,
    int nSlices,
    float angleStepDeg,
    float voxResMm = 1.0f,
    bool padPow2 = true)
{
    SweepDataset ds;
    ds.res = make_float3(voxResMm, voxResMm, voxResMm);
    ds.nSlices = nSlices;
    ds.roiW = mask.roiW;
    ds.roiH = mask.roiH;
    ds.maskData = mask.data;
    const double usPlaneLength = 76.6 - 3.9; // matches Volume3D.cpp L101
    const double pixSize = usPlaneLength / (double)mask.roiH;
    ds.pixSize = (float)pixSize;
    const double halfW = (mask.roiW / 2.0) * pixSize;

    ds.obs.reserve((size_t)nSlices * mask.activePixels);
    ds.hullSeeds.reserve((size_t)nSlices * mask.hull2D.size());
    ds.sliceImages.assign((size_t)nSlices * (size_t)mask.roiW * (size_t)mask.roiH, 0);
    ds.invPoses.resize((size_t)nSlices * 12, 0.0f);
    ds.bbMin = make_float3(1e9f, 1e9f, 1e9f);
    ds.bbMax = make_float3(-1e9f, -1e9f, -1e9f);

    const double pi = 3.14159265358979323846;
    for (int s = 0; s < nSlices; ++s) {
        double theta = (s - (nSlices - 1) * 0.5) * angleStepDeg * pi / 180.0;
        double ct = cos(theta), st = sin(theta);

        // Inverse of rotation by theta around world z:
        // local x =  ct*wx + st*wy, local y = -st*wx + ct*wy, local z = wz
        float *m = ds.invPoses.data() + s * 12;
        m[0] = (float)ct;  m[1] = (float)st;  m[2] = 0.0f; m[3] = 0.0f;
        m[4] = (float)-st; m[5] = (float)ct;  m[6] = 0.0f; m[7] = 0.0f;
        m[8] = 0.0f;       m[9] = 0.0f;       m[10] = 1.0f; m[11] = 0.0f;

        auto xform = [&](int col, int row) -> float3 {
            // Matches T_CT_IMG in Volume3D.cpp rotated around catheter roll axis (z)
            double u = col * pixSize - halfW;
            double v = row * pixSize;
            double x = v * ct;
            double y = v * st;
            double z = -u;
            return make_float3((float)x, (float)y, (float)z);
        };

        uint8_t *imgOut = ds.sliceImages.data() + (size_t)s * (size_t)mask.roiW * (size_t)mask.roiH;
        for (int r = 0; r < mask.roiH; ++r) {
            for (int c = 0; c < mask.roiW; ++c) {
                if (mask.data[(size_t)r * mask.roiW + c]) {
                    float3 p = xform(c, r);
                    // Synthetic anatomical ring/valve intensity pattern
                    float dist = sqrtf((p.x - 42.0f) * (p.x - 42.0f) + p.y * p.y + p.z * p.z);
                    float intensity = (fabsf(dist - 18.0f) < 4.0f) ? 200.0f : 40.0f;
                    imgOut[(size_t)r * mask.roiW + c] = (uint8_t)intensity;
                    ds.obs.push_back(make_float4(p.x, p.y, p.z, intensity));
                    ds.bbMin.x = std::min(ds.bbMin.x, p.x); ds.bbMax.x = std::max(ds.bbMax.x, p.x);
                    ds.bbMin.y = std::min(ds.bbMin.y, p.y); ds.bbMax.y = std::max(ds.bbMax.y, p.y);
                    ds.bbMin.z = std::min(ds.bbMin.z, p.z); ds.bbMax.z = std::max(ds.bbMax.z, p.z);
                }
            }
        }
        for (const auto &hp : mask.hull2D) {
            ds.hullSeeds.push_back(xform(hp.x, hp.y));
        }
    }

    if (padPow2) {
        ds.dims.width  = nextPow2((ds.bbMax.x - ds.bbMin.x) / ds.res.x + 1.0f);
        ds.dims.height = nextPow2((ds.bbMax.y - ds.bbMin.y) / ds.res.y + 1.0f);
        ds.dims.depth  = nextPow2((ds.bbMax.z - ds.bbMin.z) / ds.res.z + 1.0f);
    } else {
        ds.dims.width  = (size_t)ceilf((ds.bbMax.x - ds.bbMin.x) / ds.res.x) + 2;
        ds.dims.height = (size_t)ceilf((ds.bbMax.y - ds.bbMin.y) / ds.res.y) + 2;
        ds.dims.depth  = (size_t)ceilf((ds.bbMax.z - ds.bbMin.z) / ds.res.z) + 2;
    }

    // Center bounding box on power-of-two grid (matches Volume3D::calculateGPUparams)
    float mx = 0.5f * (ds.bbMax.x + ds.bbMin.x);
    float my = 0.5f * (ds.bbMax.y + ds.bbMin.y);
    float mz = 0.5f * (ds.bbMax.z + ds.bbMin.z);
    float hx = 0.5f * ds.dims.width * ds.res.x;
    float hy = 0.5f * ds.dims.height * ds.res.y;
    float hz = 0.5f * ds.dims.depth * ds.res.z;
    ds.bbMin = make_float3(mx - hx, my - hy, mz - hz);
    ds.bbMax = make_float3(mx + hx, my + hy, mz + hz);

    return ds;
}

using Clock = std::chrono::high_resolution_clock;
static double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static TimingResult runOriginal(const SweepDataset &ds, std::vector<int> &outVol) {
    TimingResult tr;
    const int nPoints = (int)ds.obs.size();
    const int nVoxels = (int)(ds.dims.width * ds.dims.height * ds.dims.depth);

    float4 *d_obs = nullptr, *d_disc = nullptr;
    int4 *d_idx = nullptr;
    int *d_vol = nullptr;
    CUDA_CHECK(cudaMalloc(&d_obs, (size_t)nPoints * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_disc, (size_t)nPoints * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_idx, (size_t)nPoints * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_vol, (size_t)nVoxels * sizeof(int)));

    auto t0 = Clock::now();
    CUDA_CHECK(cudaMemset(d_vol, -1, (size_t)nVoxels * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_obs, ds.obs.data(), (size_t)nPoints * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    double h2d = elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    CUDA_CHECK(discretizePoints(d_obs, d_disc, d_idx, nPoints, ds.res, ds.bbMin, ds.bbMax, ds.dims));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.discretizeMs = elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    CUDA_CHECK(addObsToVolume(d_idx, d_vol, nPoints, ds.dims));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.gridMs = elapsedMs(t0, Clock::now());

    // Original CPU convex hull on ALL occupied voxels + CPU nested facet check
    t0 = Clock::now();
    std::vector<int> h_vol(nVoxels);
    CUDA_CHECK(cudaMemcpy(h_vol.data(), d_vol, (size_t)nVoxels * sizeof(int), cudaMemcpyDeviceToHost));

    std::vector<coordT> pts;
    pts.reserve(nVoxels);
    size_t lin = 0;
    for (size_t k = 0; k < ds.dims.depth; ++k)
        for (size_t j = 0; j < ds.dims.height; ++j)
            for (size_t i = 0; i < ds.dims.width; ++i, ++lin)
                if (h_vol[lin] != -1) {
                    pts.push_back((coordT)i);
                    pts.push_back((coordT)j);
                    pts.push_back((coordT)k);
                }

    qhT qh_qh;
    qhT *qh = &qh_qh;
    QHULL_LIB_CHECK
    qh_zero(qh, stderr);
    char flags[] = "qhull Qt";
    qh_new_qhull(qh, 3, (int)(pts.size() / 3), pts.data(), False, flags, nullptr, stderr);
    tr.nFacets = qh->num_facets;
    tr.qhullCpuMs = elapsedMs(t0, Clock::now());

    auto tFill = Clock::now();
    const realT tol = qh->min_vertex - 2.0 * qh->DISTround;
    std::vector<facetT*> facets;
    facets.reserve(qh->num_facets);
    facetT *facet;
    FORALLfacets { facets.push_back(facet); }

    lin = 0;
    coordT pt[3];
    for (size_t k = 0; k < ds.dims.depth; ++k) {
        pt[2] = (coordT)k;
        for (size_t j = 0; j < ds.dims.height; ++j) {
            pt[1] = (coordT)j;
            for (size_t i = 0; i < ds.dims.width; ++i, ++lin) {
                pt[0] = (coordT)i;
                int insideCount = 0;
                for (facetT *f : facets) {
                    realT dist;
                    qh_distplane(qh, pt, f, &dist);
                    if (dist < tol) insideCount++;
                }
                if (insideCount != qh->num_facets) h_vol[lin] = -2;
            }
        }
    }
    qh_freeqhull(qh, !qh_ALL);
    int curlong, totlong;
    qh_memfreeshort(qh, &curlong, &totlong);

    CUDA_CHECK(cudaMemcpy(d_vol, h_vol.data(), (size_t)nVoxels * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.fillHullMs = elapsedMs(tFill, Clock::now());

    // Baseline GPU interpolate loop
    t0 = Clock::now();
    int blockSize = 256, minGrid = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&minGrid, &blockSize, orig_interpolate_kernel, 0, nVoxels));
    int gridSize = (nVoxels + blockSize - 1) / blockSize;
    int *d_flag = nullptr, h_flag = 1, nLoops = 0;
    CUDA_CHECK(cudaMalloc(&d_flag, sizeof(int)));
    while ((h_flag > 0) || (nLoops < 1000)) {
        CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int)));
        orig_interpolate_kernel<<<gridSize, blockSize>>>(d_vol, ds.dims);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(checkNegOnes(d_vol, ds.dims, d_flag));
        CUDA_CHECK(cudaMemcpy(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
        nLoops++;
    }
    CUDA_CHECK(cudaFree(d_flag));
    tr.interpIters = nLoops;
    tr.interpMs = elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    outVol.resize(nVoxels);
    CUDA_CHECK(cudaMemcpy(outVol.data(), d_vol, (size_t)nVoxels * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double d2h = elapsedMs(t0, Clock::now());
    tr.xferMs = h2d + d2h;

    CUDA_CHECK(cudaFree(d_obs)); CUDA_CHECK(cudaFree(d_disc)); CUDA_CHECK(cudaFree(d_idx)); CUDA_CHECK(cudaFree(d_vol));
    return tr;
}

static TimingResult runOptimized(const SweepDataset &ds, std::vector<int> &outVol) {
    TimingResult tr;
    const int nPoints = (int)ds.obs.size();
    const int nVoxels = (int)(ds.dims.width * ds.dims.height * ds.dims.depth);

    float4 *d_obs = nullptr;
    int4 *d_idx = nullptr;
    int *d_vol = nullptr;
    CUDA_CHECK(cudaMalloc(&d_obs, (size_t)nPoints * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_idx, (size_t)nPoints * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_vol, (size_t)nVoxels * sizeof(int)));

    auto t0 = Clock::now();
    CUDA_CHECK(cudaMemset(d_vol, -1, (size_t)nVoxels * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_obs, ds.obs.data(), (size_t)nPoints * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    double h2d = elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    CUDA_CHECK(discretizePoints(d_obs, nullptr, d_idx, nPoints, ds.res, ds.bbMin, ds.bbMax, ds.dims));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.discretizeMs = elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    CUDA_CHECK(addObsToVolume(d_idx, d_vol, nPoints, ds.dims));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.gridMs = elapsedMs(t0, Clock::now());

    // Optimized QHull on 2D mask convex hull vertices ONLY
    t0 = Clock::now();
    const float invX = (float)ds.dims.width  / (ds.bbMax.x - ds.bbMin.x);
    const float invY = (float)ds.dims.height / (ds.bbMax.y - ds.bbMin.y);
    const float invZ = (float)ds.dims.depth  / (ds.bbMax.z - ds.bbMin.z);
    std::vector<coordT> seedPts;
    seedPts.reserve(ds.hullSeeds.size() * 3);
    for (const auto &p : ds.hullSeeds) {
        int ix = std::min(std::max((int)roundf((p.x - ds.bbMin.x) * invX), 0), (int)ds.dims.width - 1);
        int iy = std::min(std::max((int)roundf((p.y - ds.bbMin.y) * invY), 0), (int)ds.dims.height - 1);
        int iz = std::min(std::max((int)roundf((p.z - ds.bbMin.z) * invZ), 0), (int)ds.dims.depth - 1);
        seedPts.push_back((coordT)ix);
        seedPts.push_back((coordT)iy);
        seedPts.push_back((coordT)iz);
    }

    qhT qh_qh;
    qhT *qh = &qh_qh;
    QHULL_LIB_CHECK
    qh_zero(qh, stderr);
    char flags[] = "qhull Qt";
    qh_new_qhull(qh, 3, (int)(seedPts.size() / 3), seedPts.data(), False, flags, nullptr, stderr);
    tr.nFacets = qh->num_facets;

    std::vector<float4> planes;
    planes.reserve(qh->num_facets);
    facetT *facet;
    FORALLfacets {
        planes.push_back(make_float4((float)facet->normal[0], (float)facet->normal[1], (float)facet->normal[2], (float)facet->offset));
    }
    const float tol = (float)(qh->min_vertex - 2.0 * qh->DISTround) + 1e-4f;
    qh_freeqhull(qh, !qh_ALL);
    int curlong, totlong;
    qh_memfreeshort(qh, &curlong, &totlong);
    tr.qhullCpuMs = elapsedMs(t0, Clock::now());

    // GPU parallel half-space fillConvHull
    auto tFill = Clock::now();
    float4 *d_planes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_planes, planes.size() * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(d_planes, planes.data(), planes.size() * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(fillConvHullGPU(d_vol, d_planes, (int)planes.size(), tol, ds.dims));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_planes));
    tr.fillHullMs = elapsedMs(tFill, Clock::now());

    // Double-buffered GPU interpolate
    t0 = Clock::now();
    CUDA_CHECK(interpolateVolume(d_vol, ds.dims, &tr.interpIters));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.interpMs = elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    outVol.resize(nVoxels);
    CUDA_CHECK(cudaMemcpy(outVol.data(), d_vol, (size_t)nVoxels * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double d2h = elapsedMs(t0, Clock::now());
    tr.xferMs = h2d + d2h;

    CUDA_CHECK(cudaFree(d_obs)); CUDA_CHECK(cudaFree(d_idx)); CUDA_CHECK(cudaFree(d_vol));
    return tr;
}

static GatherTimingResult runAnisoGaussGather(
    const SweepDataset &ds,
    float sigmaElMm,
    float sigmaInMm,
    std::vector<uint8_t> &outVol,
    double *outBlurMs = nullptr,
    const std::vector<float> *sliceWeights = nullptr)
{
    GatherTimingResult tr;
    const size_t nVoxels = ds.dims.width * ds.dims.height * ds.dims.depth;
    const size_t nSliceBytes = ds.sliceImages.size();
    uint8_t *d_slices = nullptr, *d_blurred = nullptr, *d_mask = nullptr, *d_out = nullptr;
    float *d_invPoses = nullptr, *d_tmpNum = nullptr, *d_tmpDen = nullptr, *d_weights = nullptr;

    CUDA_CHECK(cudaMalloc(&d_slices, nSliceBytes));
    CUDA_CHECK(cudaMalloc(&d_mask, ds.maskData.size()));
    CUDA_CHECK(cudaMalloc(&d_invPoses, ds.invPoses.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, nVoxels));
    if (sliceWeights != nullptr) {
        CUDA_CHECK(cudaMalloc(&d_weights, sliceWeights->size() * sizeof(float)));
    }
    if (sigmaInMm > 0.0f) {
        CUDA_CHECK(cudaMalloc(&d_blurred, nSliceBytes));
        CUDA_CHECK(cudaMalloc(&d_tmpNum, nSliceBytes * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmpDen, nSliceBytes * sizeof(float)));
    }
    CUDA_CHECK(cudaMemcpy(d_mask, ds.maskData.data(), ds.maskData.size(), cudaMemcpyHostToDevice));

    auto t0 = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_slices, ds.sliceImages.data(), nSliceBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_invPoses, ds.invPoses.data(), ds.invPoses.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (d_weights) {
        CUDA_CHECK(cudaMemcpy(d_weights, sliceWeights->data(), sliceWeights->size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double h2d = elapsedMs(t0, Clock::now());

    double blurMs = 0.0;
    const uint8_t *d_srcSlices = d_slices;
    if (sigmaInMm > 0.0f) {
        t0 = Clock::now();
        CUDA_CHECK(maskedBlurSlices2D(d_slices, d_mask, ds.nSlices, ds.roiW, ds.roiH, ds.pixSize, sigmaInMm, d_tmpNum, d_tmpDen, d_blurred));
        CUDA_CHECK(cudaDeviceSynchronize());
        blurMs = elapsedMs(t0, Clock::now());
        d_srcSlices = d_blurred;
    }
    if (outBlurMs) { *outBlurMs = blurMs; }

    t0 = Clock::now();
    CUDA_CHECK(reconstructSpatiotemporalGaussGather(
        d_srcSlices, d_mask, d_invPoses, d_weights, ds.nSlices,
        ds.roiW, ds.roiH, ds.pixSize, sigmaElMm,
        ds.bbMin, ds.bbMax, ds.dims, d_out));
    CUDA_CHECK(cudaDeviceSynchronize());
    tr.kernelMs = blurMs + elapsedMs(t0, Clock::now());

    t0 = Clock::now();
    outVol.resize(nVoxels);
    CUDA_CHECK(cudaMemcpy(outVol.data(), d_out, nVoxels, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double d2h = elapsedMs(t0, Clock::now());
    tr.xferMs = h2d + d2h;

    CUDA_CHECK(cudaFree(d_slices)); CUDA_CHECK(cudaFree(d_mask)); CUDA_CHECK(cudaFree(d_invPoses)); CUDA_CHECK(cudaFree(d_out));
    if (d_weights) { CUDA_CHECK(cudaFree(d_weights)); }
    if (d_blurred) { CUDA_CHECK(cudaFree(d_blurred)); CUDA_CHECK(cudaFree(d_tmpNum)); CUDA_CHECK(cudaFree(d_tmpDen)); }
    return tr;
}

static SweepDataset buildMultiBeatSweep(const SweepDataset &singleBeat, int beatsPerAngle) {
    SweepDataset mb;
    mb.nSlices = singleBeat.nSlices * beatsPerAngle;
    mb.roiW = singleBeat.roiW;
    mb.roiH = singleBeat.roiH;
    mb.pixSize = singleBeat.pixSize;
    mb.maskData = singleBeat.maskData;
    mb.res = singleBeat.res;
    mb.bbMin = singleBeat.bbMin;
    mb.bbMax = singleBeat.bbMax;
    mb.dims = singleBeat.dims;

    const size_t sliceStride = (size_t)mb.roiW * (size_t)mb.roiH;
    mb.sliceImages.resize((size_t)mb.nSlices * sliceStride);
    mb.invPoses.resize((size_t)mb.nSlices * 12);

    // Replicate each angle across beatsPerAngle cardiac cycles with sub-mm elevation translation micro-dither (+/-0.3 mm)
    for (int s = 0; s < singleBeat.nSlices; ++s) {
        const uint8_t *srcImg = singleBeat.sliceImages.data() + (size_t)s * sliceStride;
        const float *srcPose = singleBeat.invPoses.data() + (size_t)s * 12;
        for (int b = 0; b < beatsPerAngle; ++b) {
            int outS = s * beatsPerAngle + b;
            std::copy(srcImg, srcImg + sliceStride, mb.sliceImages.data() + (size_t)outS * sliceStride);
            float *dstPose = mb.invPoses.data() + (size_t)outS * 12;
            std::copy(srcPose, srcPose + 12, dstPose);
            float ditherMm = ((float)b - 0.5f * (beatsPerAngle - 1)) * 0.15f;
            dstPose[7] += ditherMm; // sub-mm elevation micro-dither across cardiac cycles
        }
    }
    return mb;
}

int main(int argc, char **argv) {
    std::string maskPath = (argc > 1) ? argv[1] : "Sequoia_StarTech_Size 1 (largest)80mm partial.bin";
    MaskData mask;
    if (!loadMask(maskPath, mask)) return 1;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %.1f GB)\n", prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Mask: %dx%d ROI, %d active pixels/slice, %zu 2D hull vertices\n\n",
           mask.roiW, mask.roiH, mask.activePixels, mask.hull2D.size());

    // Warm up CUDA context
    CUDA_CHECK(cudaFree(0));

    const int sliceCounts[3] = {20, 30, 40};
    for (int c = 0; c < 3; ++c) {
        int nSlices = sliceCounts[c];
        SweepDataset ds = buildSyntheticSweep(mask, nSlices, 2.0f);

        std::vector<int> volOrig, volOpt;
        std::vector<uint8_t> volGather;
        // Warm up GPU paths, then measure 5 trials
        runOptimized(ds, volOpt);
        runAnisoGaussGather(ds, 2.5f, 0.0f, volGather);
        TimingResult orig = runOriginal(ds, volOrig);

        TimingResult optAvg;
        GatherTimingResult gatherAvg;
        const int kRuns = 5;
        for (int r = 0; r < kRuns; ++r) {
            TimingResult t = runOptimized(ds, volOpt);
            optAvg.discretizeMs += t.discretizeMs / kRuns;
            optAvg.gridMs       += t.gridMs / kRuns;
            optAvg.qhullCpuMs   += t.qhullCpuMs / kRuns;
            optAvg.fillHullMs   += t.fillHullMs / kRuns;
            optAvg.interpMs     += t.interpMs / kRuns;
            optAvg.xferMs       += t.xferMs / kRuns;
            optAvg.interpIters   = t.interpIters;
            optAvg.nFacets       = t.nFacets;

            GatherTimingResult g = runAnisoGaussGather(ds, 2.5f, 0.0f, volGather);
            gatherAvg.kernelMs  += g.kernelMs / kRuns;
            gatherAvg.xferMs    += g.xferMs / kRuns;
        }

        // Compare reconstructed volumes
        size_t nVox = volOrig.size();
        size_t insideBoth = 0, exactMatch = 0, activeGather = 0;
        double sumAbsDiff = 0.0;
        for (size_t i = 0; i < nVox; ++i) {
            int a = (volOrig[i] < 0) ? 0 : volOrig[i];
            int b = (volOpt[i]  < 0) ? 0 : volOpt[i];
            if (a == b) exactMatch++;
            if (a > 0 || b > 0) {
                insideBoth++;
                sumAbsDiff += std::abs(a - b);
            }
            if (volGather[i] > 0) activeGather++;
        }

        printf("=== %d slices | Input: %zu pixels | Grid: %zux%zux%zu ===\n",
               nSlices, ds.obs.size(), ds.dims.width, ds.dims.height, ds.dims.depth);
        printf("  %-24s %12s %12s %14s\n", "Stage", "Original(ms)", "OptHull(ms)", "AnisoGauss(ms)");
        printf("  %-24s %12.2f %12.2f %14s\n", "Discretize (GPU)", orig.discretizeMs, optAvg.discretizeMs, "-");
        printf("  %-24s %12.2f %12.2f %14s\n", "Grid Data (GPU)", orig.gridMs, optAvg.gridMs, "-");
        printf("  %-24s %12.2f %12.2f %14s  (facets: %d -> %d)\n", "Convex Hull QHull (CPU)", orig.qhullCpuMs, optAvg.qhullCpuMs, "-", orig.nFacets, optAvg.nFacets);
        printf("  %-24s %12.2f %12.2f %14s\n", "Convex Hull Mask", orig.fillHullMs, optAvg.fillHullMs, "-");
        printf("  %-24s %12.2f %12.2f %14.2f  (iters: %d -> %d -> 1)\n", "Interpolate / Gather", orig.interpMs, optAvg.interpMs, gatherAvg.kernelMs, orig.interpIters, optAvg.interpIters);
        printf("  %-24s %12.2f %12.2f %14.2f\n", "Transfer (x2)", orig.xferMs, optAvg.xferMs, gatherAvg.xferMs);
        printf("  %-24s %12.2f %12.2f %14.2f  (%.0fx / %.0fx speedup)\n",
               "TOTAL", orig.totalMs(), optAvg.totalMs(), gatherAvg.totalMs(),
               orig.totalMs() / optAvg.totalMs(), orig.totalMs() / gatherAvg.totalMs());
        printf("  OptHull vs Orig: %.2f%% exact match (MAE %.2f) | AnisoGauss active voxels: %zu (vs %zu)\n\n",
               100.0 * exactMatch / (double)nVox, insideBoth ? (sumAbsDiff / insideBoth) : 0.0, activeGather, insideBoth);

        if (nSlices == 30) {
            SweepDataset ds5b = buildMultiBeatSweep(ds, 5);
            std::vector<uint8_t> vol5bRaw, vol5bBlur;
            // Warm up both 5-beat paths
            runAnisoGaussGather(ds5b, 2.5f, 0.0f, vol5bRaw);
            runAnisoGaussGather(ds5b, 2.5f, 0.5f, vol5bBlur);

            GatherTimingResult g5Raw, g5Blur;
            double blurAvgMs = 0.0;
            for (int r = 0; r < kRuns; ++r) {
                GatherTimingResult gr = runAnisoGaussGather(ds5b, 2.5f, 0.0f, vol5bRaw);
                g5Raw.kernelMs += gr.kernelMs / kRuns;
                g5Raw.xferMs   += gr.xferMs / kRuns;

                double bMs = 0.0;
                GatherTimingResult gb = runAnisoGaussGather(ds5b, 2.5f, 0.5f, vol5bBlur, &bMs);
                g5Blur.kernelMs += gb.kernelMs / kRuns;
                g5Blur.xferMs   += gb.xferMs / kRuns;
                blurAvgMs       += bMs / kRuns;
            }
            printf("=== Pose-Aware 5-Beat Gather (30 angles x 5 beats = %d posed slices | Grid: %zux%zux%zu) ===\n",
                   ds5b.nSlices, ds5b.dims.width, ds5b.dims.height, ds5b.dims.depth);
            printf("  5-Beat Raw      (sigma_el=2.5, raw)   : kernel=%.2f ms, xfer=%.2f ms, TOTAL=%.2f ms (15-phase 4D: %.1f ms e2e / %.1f ms GPU-res) [%.0fx vs 2017]\n",
                   g5Raw.kernelMs, g5Raw.xferMs, g5Raw.totalMs(), 15.0 * g5Raw.totalMs(), 15.0 * g5Raw.kernelMs, orig.totalMs() / g5Raw.totalMs());
            printf("  5-Beat Blurred  (sigma_el=2.5, in=0.5): blur=%.2f ms, gather=%.2f ms, xfer=%.2f ms, TOTAL=%.2f ms (15-phase 4D: %.1f ms e2e / %.1f ms GPU-res) [%.0fx vs 2017]\n\n",
                   blurAvgMs, g5Blur.kernelMs - blurAvgMs, g5Blur.xferMs, g5Blur.totalMs(), 15.0 * g5Blur.totalMs(), 15.0 * g5Blur.kernelMs, orig.totalMs() / g5Blur.totalMs());
        }
    }

    // High-resolution 0.5 mm 50-angle (100 deg) 4D spatiotemporal phase-weighted gather benchmark
    // Matches the 50-slice multi-beat acquisition (~200-250 posed slices/bin, sigma_el=1.5 mm, sigma_t=6.5 ms)
    const int kRunsHiRes = 5;
    const float sigmaElHi = 1.5f;
    const float sigmaTMsec = 6.5f;
    for (int padMode = 0; padMode < 2; ++padMode) {
        bool padPow2 = (padMode == 1);
        SweepDataset ds50 = buildSyntheticSweep(mask, 50, 2.0f, 0.5f, padPow2);
        // 50 angles x 4 beats = 200 posed slices (matching 201 slices/bin in vivo) and x 5 beats = 250 posed slices
        const int beatCounts[2] = {4, 5};
        for (int bi = 0; bi < 2; ++bi) {
            int nBeats = beatCounts[bi];
            SweepDataset dsMB = buildMultiBeatSweep(ds50, nBeats);

            // Realistic asynchronous 30 Hz cardiac phase offsets stratified over [-16.67, +16.67] ms
            std::vector<float> sliceWeights((size_t)dsMB.nSlices, 1.0f);
            int activeWeightSlices = 0;
            for (int s = 0; s < dsMB.nSlices; ++s) {
                int b = s % nBeats;
                float frac = (nBeats > 1) ? ((float)b / (float)(nBeats - 1) - 0.5f) : 0.0f;
                float dtMs = frac * 33.333f;
                float wt = expf(-0.5f * (dtMs * dtMs) / (sigmaTMsec * sigmaTMsec));
                sliceWeights[(size_t)s] = wt;
                if (wt >= 0.02f) { activeWeightSlices++; }
            }

            std::vector<uint8_t> volHi;
            runAnisoGaussGather(dsMB, sigmaElHi, 0.0f, volHi, nullptr, &sliceWeights); // warmup

            GatherTimingResult avg;
            for (int r = 0; r < kRunsHiRes; ++r) {
                GatherTimingResult g = runAnisoGaussGather(dsMB, sigmaElHi, 0.0f, volHi, nullptr, &sliceWeights);
                avg.kernelMs += g.kernelMs / kRunsHiRes;
                avg.xferMs   += g.xferMs / kRunsHiRes;
            }
            size_t nVox = dsMB.dims.width * dsMB.dims.height * dsMB.dims.depth;
            size_t activeVox = 0;
            for (uint8_t v : volHi) { if (v > 0) { activeVox++; } }
            double vram30MB = (double)(30ULL * nVox) / (1024.0 * 1024.0);

            printf("=== 0.5 mm 4D Spatiotemporal Gather (%s | 50 angles x %d beats = %d slices, %d active | Grid: %zux%zux%zu = %.2fM vox) ===\n",
                   padPow2 ? "PoT" : "Tight", nBeats, dsMB.nSlices, activeWeightSlices,
                   dsMB.dims.width, dsMB.dims.height, dsMB.dims.depth, (double)nVox / 1e6);
            printf("  Single phase  (sigma_el=%.1f mm, sigma_t=%.1f ms): kernel=%.2f ms, xfer=%.2f ms, TOTAL=%.2f ms (active vox: %zu)\n",
                   sigmaElHi, sigmaTMsec, avg.kernelMs, avg.xferMs, avg.totalMs(), activeVox);
            printf("  15-bin (25 Hz) full 4D : %.1f ms GPU-res (%.1f Hz) | %.1f ms e2e (incl. per-bin H2D)\n",
                   15.0 * avg.kernelMs, 1000.0 / (15.0 * avg.kernelMs), 15.0 * avg.totalMs());
            printf("  30-bin (50 Hz) full 4D : %.1f ms GPU-res (%.1f Hz) | %.1f ms e2e (incl. per-bin H2D) | 30-bin VRAM: %.1f MB\n\n",
                   30.0 * avg.kernelMs, 1000.0 / (30.0 * avg.kernelMs), 30.0 * avg.totalMs(), vram30MB);
        }
    }

    // Verify wt < 0.02f temporal early-skip path: appending out-of-phase (wt = 0.0) slices must yield identical output
    {
        SweepDataset dsTest = buildSyntheticSweep(mask, 20, 2.0f, 1.0f, false);
        std::vector<float> wBase((size_t)dsTest.nSlices, 1.0f);
        std::vector<uint8_t> volBase, volPadded;
        runAnisoGaussGather(dsTest, 2.5f, 0.0f, volBase, nullptr, &wBase);

        SweepDataset dsPadded = dsTest;
        const size_t sliceStride = (size_t)dsTest.roiW * (size_t)dsTest.roiH;
        dsPadded.nSlices = dsTest.nSlices * 2;
        dsPadded.sliceImages.resize((size_t)dsPadded.nSlices * sliceStride, 255);
        dsPadded.invPoses.resize((size_t)dsPadded.nSlices * 12);
        std::copy(dsTest.invPoses.begin(), dsTest.invPoses.end(), dsPadded.invPoses.begin() + dsTest.invPoses.size());
        std::vector<float> wPadded((size_t)dsPadded.nSlices, 0.0f);
        std::fill(wPadded.begin(), wPadded.begin() + dsTest.nSlices, 1.0f);
        runAnisoGaussGather(dsPadded, 2.5f, 0.0f, volPadded, nullptr, &wPadded);

        size_t mismatch = 0;
        for (size_t i = 0; i < volBase.size(); ++i) {
            if (volBase[i] != volPadded[i]) { mismatch++; }
        }
        printf("Temporal skip verification (wt < 0.02): %s (%zu / %zu mismatches)\n",
               mismatch == 0 ? "PASS" : "FAIL", mismatch, volBase.size());
        if (mismatch != 0) { return 1; }
    }

    return 0;
}
