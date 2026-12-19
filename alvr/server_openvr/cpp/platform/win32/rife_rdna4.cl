// High-performance AMD RDNA 4 (gfx1200 / gfx1201) Wave32 FP8 & FP16 WMMA kernels for RIFE 4.26.
// Key RDNA 4 optimizations:
//   - Native FP8 E4M3 WMMA (v_wmma_f32_16x16x16_fp8_fp8) + single-cycle v_cvt_pk_fp8_f32 in convblocks
//   - Large register-tiled WMMA (2x4 = 8 WMMAs/wave/K-step, BM=64 BN=128) with 128-bit ds_load_b128
//   - Sparse 4-tap ConvTranspose2d+PixelShuffle lastconv (skips the 5/9 zero taps = 2.25x less work)
//   - LDS-cached Head.cnn0 running img0+img1 stereo together (batch=4)
//   - Vectorized 128-bit stores in block_pack and 64-bit stores in up_acc

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef float  float4_v  __attribute__((ext_vector_type(4)));
typedef float  float8_v  __attribute__((ext_vector_type(8)));
typedef half   half4_v   __attribute__((ext_vector_type(4)));
typedef half   half8_v   __attribute__((ext_vector_type(8)));
typedef int    int2_v    __attribute__((ext_vector_type(2)));
typedef uint   uint2_v   __attribute__((ext_vector_type(2)));
typedef uint   uint4_v   __attribute__((ext_vector_type(4)));

inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }
inline float lrelu02(float v) { return v >= 0.0f ? v : (0.2f * v); }
inline float clamp_fp8(float v) { return v < -440.0f ? -440.0f : (v > 440.0f ? 440.0f : v); }

inline int pack4_fp8(float a, float b, float c, float d) {
    int p = 0;
    p = __builtin_amdgcn_cvt_pk_fp8_f32(clamp_fp8(a), clamp_fp8(b), p, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(clamp_fp8(c), clamp_fp8(d), p, true);
    return p;
}

// ============================================================================
// 1. Head cnn0 (batch=4: z=0..1 -> img0 L/R, z=2..3 -> img1 L/R)
//    Caches all 16*9*4 weights (1152 bytes) in LDS, vectorized 64-bit loads & 128-bit stores.
// ============================================================================
kernel void head_cnn0_b4_f16(
    global const half* img0Tex,
    global const half* img1Tex,
    global const half* weight,   // [16][9][4] FP16
    global const half* bias,     // [16] FP16
    global half* outBuf,         // [4, H/2, W/2, 16] FP16
    int W,
    int H,
    int rowPitchHalfs
) {
    local half ldsW[16 * 36];
    local float ldsB[16];

    int lx = (int)__builtin_amdgcn_workitem_id_x();
    int ly = (int)__builtin_amdgcn_workitem_id_y();
    int tid = ly * 16 + lx; // 0..127

    // Cooperatively load 16*36 = 576 halfs (144 uint2s) into LDS
    for (int i = tid; i < 144; i += 128) {
        ((local uint2_v*)ldsW)[i] = ((global const uint2_v*)weight)[i];
    }
    if (tid < 16) ldsB[tid] = (float)bias[tid];
    __builtin_amdgcn_s_barrier();

    int ox = (int)__builtin_amdgcn_workgroup_id_x() * 16 + lx;
    int oy = (int)__builtin_amdgcn_workgroup_id_y() * 8 + ly;
    int bSlot = (int)__builtin_amdgcn_workgroup_id_z(); // 0=img0L, 1=img0R, 2=img1L, 3=img1R
    int outW = W >> 1;
    int outH = H >> 1;
    if (ox >= outW || oy >= outH) return;

    global const half* imgTex = (bSlot < 2) ? img0Tex : img1Tex;
    int eyeOffX = (bSlot & 1) * W;

    float pix[9][3];
    for (int r = 0; r < 3; ++r) {
        int iy = oy * 2 + r - 1;
        for (int s = 0; s < 3; ++s) {
            int ix = ox * 2 + s - 1;
            int idx = r * 3 + s;
            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                half4_v h = *((global const half4_v*)(imgTex + iy * rowPitchHalfs + (eyeOffX + ix) * 4));
                pix[idx][0] = clamp01((float)h.x);
                pix[idx][1] = clamp01((float)h.y);
                pix[idx][2] = clamp01((float)h.z);
            } else {
                pix[idx][0] = 0.0f; pix[idx][1] = 0.0f; pix[idx][2] = 0.0f;
            }
        }
    }

    float out[16];
    for (int oc = 0; oc < 16; ++oc) {
        float acc = ldsB[oc];
        local const half4_v* w = (local const half4_v*)(ldsW + oc * 36);
        for (int t = 0; t < 9; ++t) {
            half4_v wt = w[t];
            acc += pix[t][0] * (float)wt.x + pix[t][1] * (float)wt.y + pix[t][2] * (float)wt.z;
        }
        out[oc] = lrelu02(acc);
    }

    global half8_v* dst = (global half8_v*)(outBuf + ((bSlot * outH + oy) * outW + ox) * 16);
    dst[0] = (half8_v)((half)out[0], (half)out[1], (half)out[2], (half)out[3],
                       (half)out[4], (half)out[5], (half)out[6], (half)out[7]);
    dst[1] = (half8_v)((half)out[8], (half)out[9], (half)out[10], (half)out[11],
                       (half)out[12], (half)out[13], (half)out[14], (half)out[15]);
}

// ============================================================================
// 2. Head unpack (batch=4: splits [4, H/2, W/2, 16] -> f0[2,H,W,4] + f1[2,H,W,4])
// ============================================================================
kernel void head_unpack_b4_f16(
    global const half* headOut,  // [4, H/2, W/2, 16]
    global half* f0Out,          // [2, H, W, 4]
    global half* f1Out,          // [2, H, W, 4]
    int W,
    int H
) {
    int mx = (int)(__builtin_amdgcn_workgroup_id_x() * 16 + __builtin_amdgcn_workitem_id_x());
    int my = (int)(__builtin_amdgcn_workgroup_id_y() * 8 + __builtin_amdgcn_workitem_id_y());
    int bSlot = (int)__builtin_amdgcn_workgroup_id_z();
    int halfW = W >> 1;
    int halfH = H >> 1;
    if (mx >= halfW || my >= halfH) return;

    int eye = bSlot & 1;
    global half* featOut = (bSlot < 2) ? f0Out : f1Out;
    global const uint2_v* src = (global const uint2_v*)(headOut + ((bSlot * halfH + my) * halfW + mx) * 16);
    for (int py = 0; py < 2; ++py) {
        for (int px = 0; px < 2; ++px) {
            *((global uint2_v*)(featOut + ((eye * H + my * 2 + py) * W + mx * 2 + px) * 4)) = src[py * 2 + px];
        }
    }
}

// ============================================================================
// 3. Fast FP16 WMMA 3x3 Conv2D (BM=16, BN=256, BK=16) for C_out == 16
//    4 Wave32s (128 threads): each wave computes 1x4 = 16x64 pixels using ds_load_b128!
//    Supports arbitrary batchN (e.g. N=4 for Head, N=2 for b4.conv0a).
// ============================================================================
kernel void conv3x3_f16_m16(
    global const half* inBuf,
    global const half* weight,   // [9, C_in/16, C_out, 16]
    global const half* bias,
    global void* outBuf,
    int batchN,
    int H_in, int W_in, int C_in,
    int H_out, int W_out, int C_out,
    int stride,
    int flags,
    float invActScale
) {
    // 24 halfs/row (48 bytes) -> 16-byte aligned for ds_load_b128!
    // Total LDS = (16 + 256) * 48 = 13,056 bytes
    local half ldsA[16 * 24];
    local half ldsB[256 * 24];

    int tid = (int)__builtin_amdgcn_workitem_id_x(); // 0..127
    int waveId = tid >> 5;
    int lane = tid & 31;
    int rc = lane & 15;
    int halfId = lane >> 4;

    int m0 = (int)__builtin_amdgcn_workgroup_id_y() * 16;
    int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 256;
    int hwOut = H_out * W_out;
    int totalPix = batchN * hwOut;

    // Each thread loads 2 pixels: tid and tid+128
    int gp0 = n0 + tid;
    int gp1 = n0 + tid + 128;
    int v0 = (gp0 < totalPix) ? 1 : 0;
    int v1 = (gp1 < totalPix) ? 1 : 0;
    int s0 = v0 ? gp0 : 0, s1 = v1 ? gp1 : 0;
    int e0 = s0 / hwOut, rem0 = s0 - e0 * hwOut, oy0 = rem0 / W_out, ox0 = rem0 - oy0 * W_out;
    int e1 = s1 / hwOut, rem1 = s1 - e1 * hwOut, oy1 = rem1 / W_out, ox1 = rem1 - oy1 * W_out;

    // Cooperative load of ldsA[16][16]: 16*16=256 halfs -> 32 threads load half8_v each!
    int aRow = tid >> 1;      // 0..63 (only 0..15 active)
    int aHalf = tid & 1;      // 0..1

    float8_v acc0 = (float8_v)(0.0f), acc1 = (float8_v)(0.0f);
    float8_v acc2 = (float8_v)(0.0f), acc3 = (float8_v)(0.0f);

    int kGroups = C_in >> 4;
    int wTapStride = kGroups * C_out * 16;
    int wGrpStride = C_out * 16;

    for (int tap = 0; tap < 9; ++tap) {
        int r = tap / 3;
        int s = tap - r * 3;
        int iy0 = oy0 * stride + r - 1, ix0 = ox0 * stride + s - 1;
        int iy1 = oy1 * stride + r - 1, ix1 = ox1 * stride + s - 1;
        int ib0 = (v0 && iy0 >= 0 && iy0 < H_in && ix0 >= 0 && ix0 < W_in) ? 1 : 0;
        int ib1 = (v1 && iy1 >= 0 && iy1 < H_in && ix1 >= 0 && ix1 < W_in) ? 1 : 0;
        int off0 = ib0 ? (((e0 * H_in + iy0) * W_in + ix0) * C_in) : 0;
        int off1 = ib1 ? (((e1 * H_in + iy1) * W_in + ix1) * C_in) : 0;

        for (int kg = 0; kg < kGroups; ++kg) {
            if (tid < 32) {
                int gm = m0 + aRow;
                local half8_v* dA = (local half8_v*)(ldsA + aRow * 24 + (aHalf << 3));
                if (gm < C_out) {
                    *dA = *((global const half8_v*)(weight + tap * wTapStride + kg * wGrpStride + gm * 16 + (aHalf << 3)));
                } else {
                    *dA = (half8_v)((half)0.0f);
                }
            }
            local half8_v* dB0 = (local half8_v*)(ldsB + tid * 24);
            if (ib0) {
                global const half8_v* ip = (global const half8_v*)(inBuf + off0 + (kg << 4));
                dB0[0] = ip[0]; dB0[1] = ip[1];
            } else {
                dB0[0] = (half8_v)((half)0.0f); dB0[1] = (half8_v)((half)0.0f);
            }
            local half8_v* dB1 = (local half8_v*)(ldsB + (tid + 128) * 24);
            if (ib1) {
                global const half8_v* ip = (global const half8_v*)(inBuf + off1 + (kg << 4));
                dB1[0] = ip[0]; dB1[1] = ip[1];
            } else {
                dB1[0] = (half8_v)((half)0.0f); dB1[1] = (half8_v)((half)0.0f);
            }

            __builtin_amdgcn_s_barrier();

            half8_v fa = *((local const half8_v*)(ldsA + rc * 24 + (halfId << 3)));
            int nw = waveId * 64 + rc;
            half8_v fb0 = *((local const half8_v*)(ldsB + (nw +  0) * 24 + (halfId << 3)));
            half8_v fb1 = *((local const half8_v*)(ldsB + (nw + 16) * 24 + (halfId << 3)));
            half8_v fb2 = *((local const half8_v*)(ldsB + (nw + 32) * 24 + (halfId << 3)));
            half8_v fb3 = *((local const half8_v*)(ldsB + (nw + 48) * 24 + (halfId << 3)));

            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb1, acc1);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb2, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb3, acc3);

            __builtin_amdgcn_s_barrier();
        }
    }

    int ocBase = m0 + (halfId << 3);
    if (ocBase >= C_out) return;
    half8_v hb = *((global const half8_v*)(bias + ocBase));
    float b0 = (float)hb.s0, b1 = (float)hb.s1, b2 = (float)hb.s2, b3 = (float)hb.s3;
    float b4 = (float)hb.s4, b5 = (float)hb.s5, b6 = (float)hb.s6, b7 = (float)hb.s7;
    int doLeaky = flags & 1;
    int doFp8 = flags & 2;

    float8_v accs[4] = { acc0, acc1, acc2, acc3 };
    for (int t = 0; t < 4; ++t) {
        int outPix = n0 + waveId * 64 + t * 16 + rc;
        if (outPix >= totalPix) continue;
        float8_v v = accs[t];
        v.s0 += b0; v.s1 += b1; v.s2 += b2; v.s3 += b3;
        v.s4 += b4; v.s5 += b5; v.s6 += b6; v.s7 += b7;
        if (doLeaky) {
            v.s0 = lrelu02(v.s0); v.s1 = lrelu02(v.s1); v.s2 = lrelu02(v.s2); v.s3 = lrelu02(v.s3);
            v.s4 = lrelu02(v.s4); v.s5 = lrelu02(v.s5); v.s6 = lrelu02(v.s6); v.s7 = lrelu02(v.s7);
        }
        if (doFp8) {
            int2_v q;
            q.x = pack4_fp8(v.s0 * invActScale, v.s1 * invActScale, v.s2 * invActScale, v.s3 * invActScale);
            q.y = pack4_fp8(v.s4 * invActScale, v.s5 * invActScale, v.s6 * invActScale, v.s7 * invActScale);
            *((global int2_v*)((global uchar*)outBuf + outPix * C_out + ocBase)) = q;
        } else {
            half8_v hv = (half8_v)((half)v.s0, (half)v.s1, (half)v.s2, (half)v.s3,
                                   (half)v.s4, (half)v.s5, (half)v.s6, (half)v.s7);
            *((global half8_v*)((global half*)outBuf + outPix * C_out + ocBase)) = hv;
        }
    }
}

// ============================================================================
// 4. Fast FP16 WMMA 3x3 Conv2D (BM=64, BN=128, BK=16) for C_out >= 32
//    4 Wave32s (2x2 wave grid): each wave computes 2x4 = 32x64 (8 WMMAs per K-step!)
//    Uses 128-bit global_load_b128 & ds_load_b128 throughout.
// ============================================================================
kernel void conv3x3_f16_m64(
    global const half* inBuf,
    global const half* weight,   // [9, C_in/16, C_out, 16]
    global const half* bias,
    global void* outBuf,
    int H_in, int W_in, int C_in,
    int H_out, int W_out, int C_out,
    int stride,
    int flags,
    float invActScale
) {
    // Total LDS = (64 + 128) * 48 = 9,216 bytes
    local half ldsA[64 * 24];
    local half ldsB[128 * 24];

    int tid = (int)__builtin_amdgcn_workitem_id_x(); // 0..127
    int waveId = tid >> 5;
    int waveM = waveId >> 1; // 0..1 (each covers 32 M)
    int waveN = waveId & 1;  // 0..1 (each covers 64 N)
    int lane = tid & 31;
    int rc = lane & 15;
    int halfId = lane >> 4;

    int m0 = (int)__builtin_amdgcn_workgroup_id_y() * 64;
    int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 128;
    int hwOut = H_out * W_out;
    int totalPix = 2 * hwOut;

    int gp = n0 + tid;
    int pValid = (gp < totalPix) ? 1 : 0;
    int gpSafe = pValid ? gp : 0;
    int pEye = gpSafe / hwOut;
    int pRem = gpSafe - pEye * hwOut;
    int pOy = pRem / W_out;
    int pOx = pRem - pOy * W_out;

    // ldsA[64][16]: 128 threads -> aRow=tid>>1 (0..63), aHalf=tid&1 (0..1) -> half8_v per thread!
    int aRow = tid >> 1;
    int aHalf = tid & 1;
    int gmA = m0 + aRow;

    float8_v c00 = (float8_v)(0.0f), c01 = (float8_v)(0.0f), c02 = (float8_v)(0.0f), c03 = (float8_v)(0.0f);
    float8_v c10 = (float8_v)(0.0f), c11 = (float8_v)(0.0f), c12 = (float8_v)(0.0f), c13 = (float8_v)(0.0f);

    int kGroups = C_in >> 4;
    int wTapStride = kGroups * C_out * 16;
    int wGrpStride = C_out * 16;

    for (int tap = 0; tap < 9; ++tap) {
        int r = tap / 3;
        int s = tap - r * 3;
        int iy = pOy * stride + r - 1;
        int ix = pOx * stride + s - 1;
        int inBounds = (pValid && iy >= 0 && iy < H_in && ix >= 0 && ix < W_in) ? 1 : 0;
        int baseInOff = inBounds ? (((pEye * H_in + iy) * W_in + ix) * C_in) : 0;

        for (int kg = 0; kg < kGroups; ++kg) {
            local half8_v* dA = (local half8_v*)(ldsA + aRow * 24 + (aHalf << 3));
            if (gmA < C_out) {
                *dA = *((global const half8_v*)(weight + tap * wTapStride + kg * wGrpStride + gmA * 16 + (aHalf << 3)));
            } else {
                *dA = (half8_v)((half)0.0f);
            }

            local half8_v* dB = (local half8_v*)(ldsB + tid * 24);
            if (inBounds) {
                global const half8_v* ip = (global const half8_v*)(inBuf + baseInOff + (kg << 4));
                dB[0] = ip[0]; dB[1] = ip[1];
            } else {
                dB[0] = (half8_v)((half)0.0f); dB[1] = (half8_v)((half)0.0f);
            }

            __builtin_amdgcn_s_barrier();

            int mw = waveM * 32 + rc;
            int nw = waveN * 64 + rc;
            half8_v fa0 = *((local const half8_v*)(ldsA + (mw +  0) * 24 + (halfId << 3)));
            half8_v fa1 = *((local const half8_v*)(ldsA + (mw + 16) * 24 + (halfId << 3)));
            half8_v fb0 = *((local const half8_v*)(ldsB + (nw +  0) * 24 + (halfId << 3)));
            half8_v fb1 = *((local const half8_v*)(ldsB + (nw + 16) * 24 + (halfId << 3)));
            half8_v fb2 = *((local const half8_v*)(ldsB + (nw + 32) * 24 + (halfId << 3)));
            half8_v fb3 = *((local const half8_v*)(ldsB + (nw + 48) * 24 + (halfId << 3)));

            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb1, c01);
            c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb2, c02);
            c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb3, c03);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb1, c11);
            c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb2, c12);
            c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb3, c13);

            __builtin_amdgcn_s_barrier();
        }
    }

    int doLeaky = flags & 1;
    int doFp8 = flags & 2;

    float8_v rows[2][4] = { { c00, c01, c02, c03 }, { c10, c11, c12, c13 } };
    for (int mi = 0; mi < 2; ++mi) {
        int ocBase = m0 + waveM * 32 + mi * 16 + (halfId << 3);
        if (ocBase >= C_out) continue;
        half8_v hb = *((global const half8_v*)(bias + ocBase));
        float b0 = (float)hb.s0, b1 = (float)hb.s1, b2 = (float)hb.s2, b3 = (float)hb.s3;
        float b4 = (float)hb.s4, b5 = (float)hb.s5, b6 = (float)hb.s6, b7 = (float)hb.s7;
        for (int t = 0; t < 4; ++t) {
            int outPix = n0 + waveN * 64 + t * 16 + rc;
            if (outPix >= totalPix) continue;
            float8_v v = rows[mi][t];
            v.s0 += b0; v.s1 += b1; v.s2 += b2; v.s3 += b3;
            v.s4 += b4; v.s5 += b5; v.s6 += b6; v.s7 += b7;
            if (doLeaky) {
                v.s0 = lrelu02(v.s0); v.s1 = lrelu02(v.s1); v.s2 = lrelu02(v.s2); v.s3 = lrelu02(v.s3);
                v.s4 = lrelu02(v.s4); v.s5 = lrelu02(v.s5); v.s6 = lrelu02(v.s6); v.s7 = lrelu02(v.s7);
            }
            if (doFp8) {
                int2_v q;
                q.x = pack4_fp8(v.s0 * invActScale, v.s1 * invActScale, v.s2 * invActScale, v.s3 * invActScale);
                q.y = pack4_fp8(v.s4 * invActScale, v.s5 * invActScale, v.s6 * invActScale, v.s7 * invActScale);
                *((global int2_v*)((global uchar*)outBuf + outPix * C_out + ocBase)) = q;
            } else {
                half8_v hv = (half8_v)((half)v.s0, (half)v.s1, (half)v.s2, (half)v.s3,
                                       (half)v.s4, (half)v.s5, (half)v.s6, (half)v.s7);
                *((global half8_v*)((global half*)outBuf + outPix * C_out + ocBase)) = hv;
            }
        }
    }
}

// ============================================================================
// 5. Sparse 4-tap FP16 WMMA lastconv (ConvTranspose2d(4,s=2,p=1) + PixelShuffle(2))
//    Workgroup z = parity p in 0..3 (py = p>>1, px = p&1).
//    Evaluates ONLY the 4 non-zero taps (dr in {py, py+1}, dc in {px, px+1}) -> 2.25x faster!
//    Weight layout: W_4tap[4 parities][4 taps][C_in/16][parityPadM][16] FP16
//      where parityPadM = 64 for numCh=13 (52 valid) or 32 for numCh=5 (20 valid).
//    Writes directly into pyrBuf[pix * (16*numCh) + parity * (4*numCh) + oc] (0 <= oc < 4*numCh).
// ============================================================================
kernel void conv_last_4tap_f16(
    global const half* inBuf,    // [2, H, W, C_in]
    global const half* weight,   // [4 parities, 4 taps, C_in/16, parityPadM, 16]
    global const half* bias,     // [4 parities, parityPadM]
    global half* pyrOut,         // [2, H, W, 16*numCh]
    int H, int W, int C_in,
    int numCh,                   // 13 (blocks 0..N-2) or 5 (final block)
    int parityPadM               // 64 (for numCh=13) or 32 (for numCh=5)
) {
    local half ldsA[64 * 24];
    local half ldsB[128 * 24];

    int tid = (int)__builtin_amdgcn_workitem_id_x(); // 0..127
    int waveId = tid >> 5;
    int waveM = waveId >> 1; // 0..1 (covers 32 M)
    int waveN = waveId & 1;  // 0..1 (covers 64 N)
    int lane = tid & 31;
    int rc = lane & 15;
    int halfId = lane >> 4;

    int parity = (int)__builtin_amdgcn_workgroup_id_z(); // 0..3
    int py = parity >> 1;
    int px = parity & 1;
    int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 128;
    int hw = H * W;
    int totalPix = 2 * hw;

    int gp = n0 + tid;
    int pValid = (gp < totalPix) ? 1 : 0;
    int gpSafe = pValid ? gp : 0;
    int pEye = gpSafe / hw;
    int pRem = gpSafe - pEye * hw;
    int pOy = pRem / W;
    int pOx = pRem - pOy * W;

    int aRow = tid >> 1;  // 0..63
    int aHalf = tid & 1;

    float8_v c00 = (float8_v)(0.0f), c01 = (float8_v)(0.0f), c02 = (float8_v)(0.0f), c03 = (float8_v)(0.0f);
    float8_v c10 = (float8_v)(0.0f), c11 = (float8_v)(0.0f), c12 = (float8_v)(0.0f), c13 = (float8_v)(0.0f);

    int kGroups = C_in >> 4;
    int wGrpStride = parityPadM * 16;
    int wTapStride = kGroups * wGrpStride;
    int wParBase = parity * 4 * wTapStride;

    for (int t4 = 0; t4 < 4; ++t4) {
        int dr = py + (t4 >> 1);
        int dc = px + (t4 & 1);
        int iy = pOy + dr - 1;
        int ix = pOx + dc - 1;
        int inBounds = (pValid && iy >= 0 && iy < H && ix >= 0 && ix < W) ? 1 : 0;
        int baseInOff = inBounds ? (((pEye * H + iy) * W + ix) * C_in) : 0;

        for (int kg = 0; kg < kGroups; ++kg) {
            local half8_v* dA = (local half8_v*)(ldsA + aRow * 24 + (aHalf << 3));
            if (aRow < parityPadM) {
                *dA = *((global const half8_v*)(weight + wParBase + t4 * wTapStride + kg * wGrpStride + aRow * 16 + (aHalf << 3)));
            } else {
                *dA = (half8_v)((half)0.0f);
            }

            local half8_v* dB = (local half8_v*)(ldsB + tid * 24);
            if (inBounds) {
                global const half8_v* ip = (global const half8_v*)(inBuf + baseInOff + (kg << 4));
                dB[0] = ip[0]; dB[1] = ip[1];
            } else {
                dB[0] = (half8_v)((half)0.0f); dB[1] = (half8_v)((half)0.0f);
            }

            __builtin_amdgcn_s_barrier();

            int mw = waveM * 32 + rc;
            int nw = waveN * 64 + rc;
            half8_v fa0 = *((local const half8_v*)(ldsA + (mw +  0) * 24 + (halfId << 3)));
            half8_v fb0 = *((local const half8_v*)(ldsB + (nw +  0) * 24 + (halfId << 3)));
            half8_v fb1 = *((local const half8_v*)(ldsB + (nw + 16) * 24 + (halfId << 3)));
            half8_v fb2 = *((local const half8_v*)(ldsB + (nw + 32) * 24 + (halfId << 3)));
            half8_v fb3 = *((local const half8_v*)(ldsB + (nw + 48) * 24 + (halfId << 3)));

            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb1, c01);
            c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb2, c02);
            c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa0, fb3, c03);

            if (waveM * 32 + 16 < parityPadM) {
                half8_v fa1 = *((local const half8_v*)(ldsA + (mw + 16) * 24 + (halfId << 3)));
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb1, c11);
                c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb2, c12);
                c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa1, fb3, c13);
            }

            __builtin_amdgcn_s_barrier();
        }
    }

    int parValid = 4 * numCh; // 52 or 20
    int quadStride = 16 * numCh; // 208 or 80
    int parOff = parity * parValid;
    global const half* bPar = bias + parity * parityPadM;

    float8_v rows[2][4] = { { c00, c01, c02, c03 }, { c10, c11, c12, c13 } };
    for (int mi = 0; mi < 2; ++mi) {
        int ocBase = waveM * 32 + mi * 16 + (halfId << 3);
        if (ocBase >= parValid) continue;
        half8_v hb = *((global const half8_v*)(bPar + ocBase));
        float bv[8] = { (float)hb.s0, (float)hb.s1, (float)hb.s2, (float)hb.s3,
                        (float)hb.s4, (float)hb.s5, (float)hb.s6, (float)hb.s7 };
        for (int t = 0; t < 4; ++t) {
            int outPix = n0 + waveN * 64 + t * 16 + rc;
            if (outPix >= totalPix) continue;
            float8_v v = rows[mi][t];
            float fv[8] = { v.s0+bv[0], v.s1+bv[1], v.s2+bv[2], v.s3+bv[3],
                            v.s4+bv[4], v.s5+bv[5], v.s6+bv[6], v.s7+bv[7] };
            global half* dst = pyrOut + outPix * quadStride + parOff + ocBase;
            if (ocBase + 8 <= parValid) {
                dst[0]=(half)fv[0]; dst[1]=(half)fv[1]; dst[2]=(half)fv[2]; dst[3]=(half)fv[3];
                dst[4]=(half)fv[4]; dst[5]=(half)fv[5]; dst[6]=(half)fv[6]; dst[7]=(half)fv[7];
            } else {
                for (int i = 0; i < parValid - ocBase; ++i) dst[i] = (half)fv[i];
            }
        }
    }
}

// ============================================================================
// 6. Native RDNA 4 FP8 E4M3 WMMA 3x3 Conv2D:
//    - conv3x3_fp8_m32 (BM=32, BN=128, BK=32) for C == 32 (b4)
//    - conv3x3_fp8_m64 (BM=64, BN=128, BK=32) for C >= 64 (b0..b3)
//    16 FP8 WMMAs per barrier in m64! Uses 128-bit global loads + 64-bit ds_load_b64!
// ============================================================================
kernel void conv3x3_fp8_m32(
    global const uchar* inBuf,   // [2, H, W, 32] FP8
    global const uchar* weight,  // [9, 1, 32, 32] FP8
    global const float* wScale,
    global const float* bias,
    global void* outBuf,
    int H, int W, int C,
    int flags,
    float invActScale
) {
    // 40 bytes/row (10 ints -> 8-byte aligned for ds_load_b64!)
    // Total LDS = (32 + 128) * 40 = 6,400 bytes
    local uint ldsA[32 * 10];
    local uint ldsB[128 * 10];

    int tid = (int)__builtin_amdgcn_workitem_id_x();
    int waveId = tid >> 5;
    int waveM = waveId >> 1; // 0..1 (each covers 16 M)
    int waveN = waveId & 1;  // 0..1 (each covers 64 N)
    int lane = tid & 31;
    int rc = lane & 15;
    int halfId = lane >> 4;

    int m0 = (int)__builtin_amdgcn_workgroup_id_y() * 32;
    int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 128;
    int hw = H * W;
    int totalPix = 2 * hw;

    int gp = n0 + tid;
    int pValid = (gp < totalPix) ? 1 : 0;
    int gpSafe = pValid ? gp : 0;
    int pEye = gpSafe / hw;
    int pRem = gpSafe - pEye * hw;
    int pOy = pRem / W;
    int pOx = pRem - pOy * W;

    // ldsA[32][32 bytes]: 64 threads load 16 bytes (uint4_v) each!
    int aRow = tid >> 1;
    int aHalf = tid & 1;

    float8_v acc0 = (float8_v)(0.0f), acc1 = (float8_v)(0.0f);
    float8_v acc2 = (float8_v)(0.0f), acc3 = (float8_v)(0.0f);

    int kGroups = C >> 5;
    int wGrpStride = C * 32;
    int wTapStride = kGroups * wGrpStride;

    for (int tap = 0; tap < 9; ++tap) {
        int r = tap / 3;
        int s = tap - r * 3;
        int iy = pOy + r - 1;
        int ix = pOx + s - 1;
        int inBounds = (pValid && iy >= 0 && iy < H && ix >= 0 && ix < W) ? 1 : 0;
        int baseInOff = inBounds ? (((pEye * H + iy) * W + ix) * C) : 0;

        for (int kg = 0; kg < kGroups; ++kg) {
            if (tid < 64) {
                uint4_v wv = *((global const uint4_v*)(weight + tap * wTapStride + kg * wGrpStride + (m0 + aRow) * 32 + (aHalf << 4)));
                local uint* dA = ldsA + aRow * 10 + (aHalf << 2);
                dA[0] = wv.x; dA[1] = wv.y; dA[2] = wv.z; dA[3] = wv.w;
            }
            local uint* dB = ldsB + tid * 10;
            if (inBounds) {
                global const uint4_v* ip = (global const uint4_v*)(inBuf + baseInOff + (kg << 5));
                uint4_v v0 = ip[0], v1 = ip[1];
                dB[0] = v0.x; dB[1] = v0.y; dB[2] = v0.z; dB[3] = v0.w;
                dB[4] = v1.x; dB[5] = v1.y; dB[6] = v1.z; dB[7] = v1.w;
            } else {
                for (int i = 0; i < 8; ++i) dB[i] = 0u;
            }

            __builtin_amdgcn_s_barrier();

            int aBase = (waveM * 16 + rc) * 10 + (halfId << 1);
            int nw = waveN * 64 + rc;
            int b0 = (nw +  0) * 10 + (halfId << 1);
            int b1 = (nw + 16) * 10 + (halfId << 1);
            int b2 = (nw + 32) * 10 + (halfId << 1);
            int b3 = (nw + 48) * 10 + (halfId << 1);

            for (int ks = 0; ks < 8; ks += 4) {
                int2_v fa  = *((local const int2_v*)(ldsA + aBase + ks));
                int2_v fb0 = *((local const int2_v*)(ldsB + b0 + ks));
                int2_v fb1 = *((local const int2_v*)(ldsB + b1 + ks));
                int2_v fb2 = *((local const int2_v*)(ldsB + b2 + ks));
                int2_v fb3 = *((local const int2_v*)(ldsB + b3 + ks));
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb1, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb2, acc2);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb3, acc3);
            }

            __builtin_amdgcn_s_barrier();
        }
    }

    int ocBase = m0 + waveM * 16 + (halfId << 3);
    float8_v sc = *((global const float8_v*)(wScale + ocBase));
    float8_v bs = *((global const float8_v*)(bias + ocBase));
    int doFp8 = flags & 2;

    float8_v accs[4] = { acc0, acc1, acc2, acc3 };
    for (int t = 0; t < 4; ++t) {
        int outPix = n0 + waveN * 64 + t * 16 + rc;
        if (outPix >= totalPix) continue;
        float8_v v = accs[t] * sc + bs;
        v.s0 = lrelu02(v.s0); v.s1 = lrelu02(v.s1); v.s2 = lrelu02(v.s2); v.s3 = lrelu02(v.s3);
        v.s4 = lrelu02(v.s4); v.s5 = lrelu02(v.s5); v.s6 = lrelu02(v.s6); v.s7 = lrelu02(v.s7);
        if (doFp8) {
            int2_v q;
            q.x = pack4_fp8(v.s0 * invActScale, v.s1 * invActScale, v.s2 * invActScale, v.s3 * invActScale);
            q.y = pack4_fp8(v.s4 * invActScale, v.s5 * invActScale, v.s6 * invActScale, v.s7 * invActScale);
            *((global int2_v*)((global uchar*)outBuf + outPix * C + ocBase)) = q;
        } else {
            half8_v hv = (half8_v)((half)v.s0, (half)v.s1, (half)v.s2, (half)v.s3,
                                   (half)v.s4, (half)v.s5, (half)v.s6, (half)v.s7);
            *((global half8_v*)((global half*)outBuf + outPix * C + ocBase)) = hv;
        }
    }
}

kernel void conv3x3_fp8_m64(
    global const uchar* inBuf,   // [2, H, W, C] FP8 (C multiple of 64 or 32 >= 64)
    global const uchar* weight,  // [9, C/32, C, 32] FP8
    global const float* wScale,
    global const float* bias,
    global void* outBuf,
    int H, int W, int C,
    int flags,
    float invActScale
) {
    // Total LDS = (64 + 128) * 40 = 7,680 bytes
    local uint ldsA[64 * 10];
    local uint ldsB[128 * 10];

    int tid = (int)__builtin_amdgcn_workitem_id_x();
    int waveId = tid >> 5;
    int waveM = waveId >> 1; // 0..1 (each covers 32 M)
    int waveN = waveId & 1;  // 0..1 (each covers 64 N)
    int lane = tid & 31;
    int rc = lane & 15;
    int halfId = lane >> 4;

    int m0 = (int)__builtin_amdgcn_workgroup_id_y() * 64;
    int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 128;
    int hw = H * W;
    int totalPix = 2 * hw;

    int gp = n0 + tid;
    int pValid = (gp < totalPix) ? 1 : 0;
    int gpSafe = pValid ? gp : 0;
    int pEye = gpSafe / hw;
    int pRem = gpSafe - pEye * hw;
    int pOy = pRem / W;
    int pOx = pRem - pOy * W;

    // ldsA[64][32 bytes]: 128 threads -> aRow=tid>>1 (0..63), aHalf=tid&1 -> 16 bytes (uint4_v)/thread!
    int aRow = tid >> 1;
    int aHalf = tid & 1;
    int gmA = m0 + aRow;

    float8_v c00 = (float8_v)(0.0f), c01 = (float8_v)(0.0f), c02 = (float8_v)(0.0f), c03 = (float8_v)(0.0f);
    float8_v c10 = (float8_v)(0.0f), c11 = (float8_v)(0.0f), c12 = (float8_v)(0.0f), c13 = (float8_v)(0.0f);

    int kGroups = C >> 5;
    int wGrpStride = C * 32;
    int wTapStride = kGroups * wGrpStride;

    for (int tap = 0; tap < 9; ++tap) {
        int r = tap / 3;
        int s = tap - r * 3;
        int iy = pOy + r - 1;
        int ix = pOx + s - 1;
        int inBounds = (pValid && iy >= 0 && iy < H && ix >= 0 && ix < W) ? 1 : 0;
        int baseInOff = inBounds ? (((pEye * H + iy) * W + ix) * C) : 0;

        for (int kg = 0; kg < kGroups; ++kg) {
            local uint* dA = ldsA + aRow * 10 + (aHalf << 2);
            if (gmA < C) {
                uint4_v wv = *((global const uint4_v*)(weight + tap * wTapStride + kg * wGrpStride + gmA * 32 + (aHalf << 4)));
                dA[0] = wv.x; dA[1] = wv.y; dA[2] = wv.z; dA[3] = wv.w;
            } else {
                dA[0] = 0u; dA[1] = 0u; dA[2] = 0u; dA[3] = 0u;
            }

            local uint* dB = ldsB + tid * 10;
            if (inBounds) {
                global const uint4_v* ip = (global const uint4_v*)(inBuf + baseInOff + (kg << 5));
                uint4_v v0 = ip[0], v1 = ip[1];
                dB[0] = v0.x; dB[1] = v0.y; dB[2] = v0.z; dB[3] = v0.w;
                dB[4] = v1.x; dB[5] = v1.y; dB[6] = v1.z; dB[7] = v1.w;
            } else {
                for (int i = 0; i < 8; ++i) dB[i] = 0u;
            }

            __builtin_amdgcn_s_barrier();

            int aBase0 = (waveM * 32 + rc) * 10 + (halfId << 1);
            int aBase1 = (waveM * 32 + 16 + rc) * 10 + (halfId << 1);
            int nw = waveN * 64 + rc;
            int b0 = (nw +  0) * 10 + (halfId << 1);
            int b1 = (nw + 16) * 10 + (halfId << 1);
            int b2 = (nw + 32) * 10 + (halfId << 1);
            int b3 = (nw + 48) * 10 + (halfId << 1);

            for (int ks = 0; ks < 8; ks += 4) {
                int2_v fa0 = *((local const int2_v*)(ldsA + aBase0 + ks));
                int2_v fa1 = *((local const int2_v*)(ldsA + aBase1 + ks));
                int2_v fb0 = *((local const int2_v*)(ldsB + b0 + ks));
                int2_v fb1 = *((local const int2_v*)(ldsB + b1 + ks));
                int2_v fb2 = *((local const int2_v*)(ldsB + b2 + ks));
                int2_v fb3 = *((local const int2_v*)(ldsB + b3 + ks));
                c00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb0, c00);
                c01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb1, c01);
                c02 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb2, c02);
                c03 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb3, c03);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb1, c11);
                c12 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb2, c12);
                c13 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb3, c13);
            }

            __builtin_amdgcn_s_barrier();
        }
    }

    int doFp8 = flags & 2;
    float8_v rows[2][4] = { { c00, c01, c02, c03 }, { c10, c11, c12, c13 } };
    for (int mi = 0; mi < 2; ++mi) {
        int ocBase = m0 + waveM * 32 + mi * 16 + (halfId << 3);
        if (ocBase >= C) continue;
        float8_v sc = *((global const float8_v*)(wScale + ocBase));
        float8_v bs = *((global const float8_v*)(bias + ocBase));
        for (int t = 0; t < 4; ++t) {
            int outPix = n0 + waveN * 64 + t * 16 + rc;
            if (outPix >= totalPix) continue;
            float8_v v = rows[mi][t] * sc + bs;
            v.s0 = lrelu02(v.s0); v.s1 = lrelu02(v.s1); v.s2 = lrelu02(v.s2); v.s3 = lrelu02(v.s3);
            v.s4 = lrelu02(v.s4); v.s5 = lrelu02(v.s5); v.s6 = lrelu02(v.s6); v.s7 = lrelu02(v.s7);
            if (doFp8) {
                int2_v q;
                q.x = pack4_fp8(v.s0 * invActScale, v.s1 * invActScale, v.s2 * invActScale, v.s3 * invActScale);
                q.y = pack4_fp8(v.s4 * invActScale, v.s5 * invActScale, v.s6 * invActScale, v.s7 * invActScale);
                *((global int2_v*)((global uchar*)outBuf + outPix * C + ocBase)) = q;
            } else {
                half8_v hv = (half8_v)((half)v.s0, (half)v.s1, (half)v.s2, (half)v.s3,
                                       (half)v.s4, (half)v.s5, (half)v.s6, (half)v.s7);
                *((global half8_v*)((global half*)outBuf + outPix * C + ocBase)) = hv;
            }
        }
    }
}

// Small-spatial FP8 WMMA kernel (BM=32, BN=32, BK=32, 4 Wave32s = 2x2 x 16x16)
// Keeps all 64 CUs saturated on coarse blocks b0 (15x15) and b1 (30x30)!
kernel void conv3x3_fp8_small(
    global const uchar* inBuf,
    global const uchar* weight,
    global const float* wScale,
    global const float* bias,
    global void* outBuf,
    int H, int W, int C,
    int flags,
    float invActScale
) {
    // Total LDS = (32 + 32) * 40 = 2,560 bytes -> massive occupancy!
    local uint ldsA[32 * 10];
    local uint ldsB[32 * 10];

    int tid = (int)__builtin_amdgcn_workitem_id_x(); // 0..127
    int waveId = tid >> 5;
    int waveM = waveId >> 1; // 0..1 (16 M each)
    int waveN = waveId & 1;  // 0..1 (16 N each)
    int lane = tid & 31;
    int rc = lane & 15;
    int halfId = lane >> 4;

    int m0 = (int)__builtin_amdgcn_workgroup_id_y() * 32;
    int n0 = (int)__builtin_amdgcn_workgroup_id_x() * 32;
    int hw = H * W;
    int totalPix = 2 * hw;

    // 128 threads load 32x32 bytes of A and 32x32 bytes of B: 8 bytes (uint2) per thread!
    int row = tid >> 2;        // 0..31
    int colInt = (tid & 3) << 1; // 0,2,4,6 (8 bytes)
    int gmA = m0 + row;
    int gp = n0 + row;
    int pValid = (gp < totalPix) ? 1 : 0;
    int gpSafe = pValid ? gp : 0;
    int pEye = gpSafe / hw;
    int pRem = gpSafe - pEye * hw;
    int pOy = pRem / W;
    int pOx = pRem - pOy * W;

    float8_v acc = (float8_v)(0.0f);
    int kGroups = C >> 5;
    int wGrpStride = C * 32;
    int wTapStride = kGroups * wGrpStride;

    for (int tap = 0; tap < 9; ++tap) {
        int r = tap / 3;
        int s = tap - r * 3;
        int iy = pOy + r - 1;
        int ix = pOx + s - 1;
        int inBounds = (pValid && iy >= 0 && iy < H && ix >= 0 && ix < W) ? 1 : 0;
        int baseInOff = inBounds ? (((pEye * H + iy) * W + ix) * C) : 0;

        for (int kg = 0; kg < kGroups; ++kg) {
            uint2_v wv = *((global const uint2_v*)(weight + tap * wTapStride + kg * wGrpStride + gmA * 32 + (colInt << 2)));
            ldsA[row * 10 + colInt + 0] = wv.x;
            ldsA[row * 10 + colInt + 1] = wv.y;

            if (inBounds) {
                uint2_v iv = *((global const uint2_v*)(inBuf + baseInOff + (kg << 5) + (colInt << 2)));
                ldsB[row * 10 + colInt + 0] = iv.x;
                ldsB[row * 10 + colInt + 1] = iv.y;
            } else {
                ldsB[row * 10 + colInt + 0] = 0u;
                ldsB[row * 10 + colInt + 1] = 0u;
            }

            __builtin_amdgcn_s_barrier();

            int aBase = (waveM * 16 + rc) * 10 + (halfId << 1);
            int bBase = (waveN * 16 + rc) * 10 + (halfId << 1);
            int2_v fa0 = *((local const int2_v*)(ldsA + aBase));
            int2_v fb0 = *((local const int2_v*)(ldsB + bBase));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb0, acc);
            int2_v fa1 = *((local const int2_v*)(ldsA + aBase + 4));
            int2_v fb1 = *((local const int2_v*)(ldsB + bBase + 4));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb1, acc);

            __builtin_amdgcn_s_barrier();
        }
    }

    int outPix = n0 + waveN * 16 + rc;
    if (outPix >= totalPix) return;
    int ocBase = m0 + waveM * 16 + (halfId << 3);
    float8_v sc = *((global const float8_v*)(wScale + ocBase));
    float8_v bs = *((global const float8_v*)(bias + ocBase));
    float8_v v = acc * sc + bs;
    v.s0 = lrelu02(v.s0); v.s1 = lrelu02(v.s1); v.s2 = lrelu02(v.s2); v.s3 = lrelu02(v.s3);
    v.s4 = lrelu02(v.s4); v.s5 = lrelu02(v.s5); v.s6 = lrelu02(v.s6); v.s7 = lrelu02(v.s7);
    if (flags & 2) {
        int2_v q;
        q.x = pack4_fp8(v.s0 * invActScale, v.s1 * invActScale, v.s2 * invActScale, v.s3 * invActScale);
        q.y = pack4_fp8(v.s4 * invActScale, v.s5 * invActScale, v.s6 * invActScale, v.s7 * invActScale);
        *((global int2_v*)((global uchar*)outBuf + outPix * C + ocBase)) = q;
    } else {
        half8_v hv = (half8_v)((half)v.s0, (half)v.s1, (half)v.s2, (half)v.s3,
                               (half)v.s4, (half)v.s5, (half)v.s6, (half)v.s7);
        *((global half8_v*)((global half*)outBuf + outPix * C + ocBase)) = hv;
    }
}

// ============================================================================
// 7. Parity-grouped Pyramid helpers + vectorized block_pack_f16 & up_acc_f16
//    pyrBase matches conv_last_4tap_f16 layout:
//      parity = ((yb & 2) | ((xb & 2) >> 1))   in 0..3
//      sub    = (((yb & 1) << 1) | (xb & 1))   in 0..3
//      slot   = (parity * 4 + sub) * numCh
// ============================================================================
inline int pyrBase(int eyeOff, int w4, int quadStride, int numCh, int yb, int xb) {
    int parity = (yb & 2) | ((xb & 2) >> 1);
    int sub = ((yb & 1) << 1) | (xb & 1);
    return eyeOff + ((yb >> 2) * w4 + (xb >> 2)) * quadStride + ((parity * 4 + sub) * numCh);
}

inline void expandLevelHip(
    global const half* tb,
    int W, int H, int sc, int numCh, int eye, int X, int Y,
    float* flowAcc, float* mkOut, float* featOut,
    int readMask, int readFeat
) {
    int wb = W / sc;
    int hb = H / sc;
    int w4 = wb >> 2;
    int h4 = hb >> 2;
    int quadStride = 16 * numCh;
    int eyeOff = eye * (h4 * w4 * quadStride);

    if (sc == 1) {
        global const half* p = tb + pyrBase(eyeOff, w4, quadStride, numCh, Y, X);
        flowAcc[0] += (float)p[0];
        flowAcc[1] += (float)p[1];
        flowAcc[2] += (float)p[2];
        flowAcc[3] += (float)p[3];
        if (readMask) *mkOut = (float)p[4];
        if (readFeat) {
            for (int c = 0; c < 8; ++c) featOut[c] = (float)p[5 + c];
        }
        return;
    }

    float inv = 1.0f / (float)sc;
    float sx = ((float)X + 0.5f) * inv - 0.5f;
    float sy = ((float)Y + 0.5f) * inv - 0.5f;
    if (sx < 0.0f) sx = 0.0f;
    if (sy < 0.0f) sy = 0.0f;
    int x0 = (int)sx; if (x0 > wb - 1) x0 = wb - 1;
    int y0 = (int)sy; if (y0 > hb - 1) y0 = hb - 1;
    int x1 = x0 + 1; if (x1 > wb - 1) x1 = wb - 1;
    int y1 = y0 + 1; if (y1 > hb - 1) y1 = hb - 1;
    float lx = sx - (float)x0;
    float ly = sy - (float)y0;
    float w00 = (1.0f - lx) * (1.0f - ly);
    float w01 = lx * (1.0f - ly);
    float w10 = (1.0f - lx) * ly;
    float w11 = lx * ly;

    global const half* p00 = tb + pyrBase(eyeOff, w4, quadStride, numCh, y0, x0);
    global const half* p01 = tb + pyrBase(eyeOff, w4, quadStride, numCh, y0, x1);
    global const half* p10 = tb + pyrBase(eyeOff, w4, quadStride, numCh, y1, x0);
    global const half* p11 = tb + pyrBase(eyeOff, w4, quadStride, numCh, y1, x1);
    float mul = (float)sc;

    for (int c = 0; c < 4; ++c) {
        float v = (float)p00[c] * w00 + (float)p01[c] * w01 + (float)p10[c] * w10 + (float)p11[c] * w11;
        flowAcc[c] += v * mul;
    }
    if (readMask) {
        *mkOut = (float)p00[4] * w00 + (float)p01[4] * w01 + (float)p10[4] * w10 + (float)p11[4] * w11;
    }
    if (readFeat) {
        for (int c = 0; c < 8; ++c) {
            featOut[c] = (float)p00[5 + c] * w00 + (float)p01[5 + c] * w01
                       + (float)p10[5 + c] * w10 + (float)p11[5 + c] * w11;
        }
    }
}

inline void sampleBorderRGB(
    global const half* imgTex, int W, int H, int rowPitchHalfs, int eyeOffX,
    float x, float y, float* outRgb
) {
    float cx = x < 0.0f ? 0.0f : (x > (float)(W - 1) ? (float)(W - 1) : x);
    float cy = y < 0.0f ? 0.0f : (y > (float)(H - 1) ? (float)(H - 1) : y);
    int x0 = (int)cx;
    int y0 = (int)cy;
    int x1 = (x0 + 1 < W) ? (x0 + 1) : (W - 1);
    int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w01 = fx * (1.0f - fy);
    float w10 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    half4_v p00 = *((global const half4_v*)(imgTex + y0 * rowPitchHalfs + (eyeOffX + x0) * 4));
    half4_v p01 = *((global const half4_v*)(imgTex + y0 * rowPitchHalfs + (eyeOffX + x1) * 4));
    half4_v p10 = *((global const half4_v*)(imgTex + y1 * rowPitchHalfs + (eyeOffX + x0) * 4));
    half4_v p11 = *((global const half4_v*)(imgTex + y1 * rowPitchHalfs + (eyeOffX + x1) * 4));
    outRgb[0] = clamp01((float)p00.x)*w00 + clamp01((float)p01.x)*w01 + clamp01((float)p10.x)*w10 + clamp01((float)p11.x)*w11;
    outRgb[1] = clamp01((float)p00.y)*w00 + clamp01((float)p01.y)*w01 + clamp01((float)p10.y)*w10 + clamp01((float)p11.y)*w11;
    outRgb[2] = clamp01((float)p00.z)*w00 + clamp01((float)p01.z)*w01 + clamp01((float)p10.z)*w10 + clamp01((float)p11.z)*w11;
}

inline void sampleBorderFeat(
    global const half* featBuf, int W, int H, int eye,
    float x, float y, float* outF
) {
    float cx = x < 0.0f ? 0.0f : (x > (float)(W - 1) ? (float)(W - 1) : x);
    float cy = y < 0.0f ? 0.0f : (y > (float)(H - 1) ? (float)(H - 1) : y);
    int x0 = (int)cx;
    int y0 = (int)cy;
    int x1 = (x0 + 1 < W) ? (x0 + 1) : (W - 1);
    int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w01 = fx * (1.0f - fy);
    float w10 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    int eyeBase = eye * H * W;
    half4_v p00 = *((global const half4_v*)(featBuf + (eyeBase + y0 * W + x0) * 4));
    half4_v p01 = *((global const half4_v*)(featBuf + (eyeBase + y0 * W + x1) * 4));
    half4_v p10 = *((global const half4_v*)(featBuf + (eyeBase + y1 * W + x0) * 4));
    half4_v p11 = *((global const half4_v*)(featBuf + (eyeBase + y1 * W + x1) * 4));
    outF[0] = (float)p00.x*w00 + (float)p01.x*w01 + (float)p10.x*w10 + (float)p11.x*w11;
    outF[1] = (float)p00.y*w00 + (float)p01.y*w01 + (float)p10.y*w10 + (float)p11.y*w11;
    outF[2] = (float)p00.z*w00 + (float)p01.z*w01 + (float)p10.z*w10 + (float)p11.z*w11;
    outF[3] = (float)p00.w*w00 + (float)p01.w*w01 + (float)p10.w*w10 + (float)p11.w*w11;
}

kernel void block_pack_f16(
    global const half* img0Tex,
    global const half* img1Tex,
    global const half* f0Buf,
    global const half* f1Buf,
    global const half* pyr0,
    global const half* pyr1,
    global const half* pyr2,
    global const half* pyr3,
    global const float* d_tVal,
    global half* packOut,
    int W, int H, int rowPitchHalfs,
    int blockIdx, int scale,
    int sc0, int sc1, int sc2, int sc3
) {
    int x = (int)(__builtin_amdgcn_workgroup_id_x() * 16 + __builtin_amdgcn_workitem_id_x());
    int y = (int)(__builtin_amdgcn_workgroup_id_y() * 8 + __builtin_amdgcn_workitem_id_y());
    int eye = (int)__builtin_amdgcn_workgroup_id_z();
    int w = W / scale;
    int h = H / scale;
    if (x >= w || y >= h) return;

    float tVal = *d_tVal;
    int eyeOffX = eye * W;
    int taps = (scale == 1) ? 1 : 2;
    int x0 = (scale == 1) ? x : (scale * x + (scale >> 1) - 1);
    int y0 = (scale == 1) ? y : (scale * y + (scale >> 1) - 1);

    float sumA[3] = {0, 0, 0}, sumB[3] = {0, 0, 0};
    float sumFA[4] = {0, 0, 0, 0}, sumFB[4] = {0, 0, 0, 0};
    float sumMk = 0.0f;
    float sumFl[4] = {0, 0, 0, 0};
    float sumFeat[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int dy = 0; dy < taps; ++dy) {
        for (int dx = 0; dx < taps; ++dx) {
            int px = x0 + dx;
            int py = y0 + dy;
            if (blockIdx == 0) {
                half4_v pA = *((global const half4_v*)(img0Tex + py * rowPitchHalfs + (eyeOffX + px) * 4));
                half4_v pB = *((global const half4_v*)(img1Tex + py * rowPitchHalfs + (eyeOffX + px) * 4));
                half4_v fA = *((global const half4_v*)(f0Buf + ((eye * H + py) * W + px) * 4));
                half4_v fB = *((global const half4_v*)(f1Buf + ((eye * H + py) * W + px) * 4));
                sumA[0]+=clamp01((float)pA.x); sumA[1]+=clamp01((float)pA.y); sumA[2]+=clamp01((float)pA.z);
                sumB[0]+=clamp01((float)pB.x); sumB[1]+=clamp01((float)pB.y); sumB[2]+=clamp01((float)pB.z);
                sumFA[0]+=(float)fA.x; sumFA[1]+=(float)fA.y; sumFA[2]+=(float)fA.z; sumFA[3]+=(float)fA.w;
                sumFB[0]+=(float)fB.x; sumFB[1]+=(float)fB.y; sumFB[2]+=(float)fB.z; sumFB[3]+=(float)fB.w;
            } else {
                float fl[4] = {0, 0, 0, 0};
                float mk = 0.0f;
                float ft[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (blockIdx >= 1) expandLevelHip(pyr0, W, H, sc0, 13, eye, px, py, fl, &mk, ft, blockIdx == 1, blockIdx == 1);
                if (blockIdx >= 2) expandLevelHip(pyr1, W, H, sc1, 13, eye, px, py, fl, &mk, ft, blockIdx == 2, blockIdx == 2);
                if (blockIdx >= 3) expandLevelHip(pyr2, W, H, sc2, 13, eye, px, py, fl, &mk, ft, blockIdx == 3, blockIdx == 3);
                if (blockIdx >= 4) expandLevelHip(pyr3, W, H, sc3, 13, eye, px, py, fl, &mk, ft, blockIdx == 4, blockIdx == 4);

                float rgbA[3], rgbB[3], wFA[4], wFB[4];
                sampleBorderRGB(img0Tex, W, H, rowPitchHalfs, eyeOffX, (float)px + fl[0], (float)py + fl[1], rgbA);
                sampleBorderRGB(img1Tex, W, H, rowPitchHalfs, eyeOffX, (float)px + fl[2], (float)py + fl[3], rgbB);
                sampleBorderFeat(f0Buf, W, H, eye, (float)px + fl[0], (float)py + fl[1], wFA);
                sampleBorderFeat(f1Buf, W, H, eye, (float)px + fl[2], (float)py + fl[3], wFB);
                for (int c = 0; c < 3; ++c) { sumA[c] += rgbA[c]; sumB[c] += rgbB[c]; }
                for (int c = 0; c < 4; ++c) { sumFA[c] += wFA[c]; sumFB[c] += wFB[c]; sumFl[c] += fl[c]; }
                sumMk += mk;
                for (int c = 0; c < 8; ++c) sumFeat[c] += ft[c];
            }
        }
    }

    float invTaps = 1.0f / (float)(taps * taps);
    if (blockIdx == 0) {
        global half8_v* dst = (global half8_v*)(packOut + ((eye * h + y) * w + x) * 16);
        dst[0] = (half8_v)(
            (half)(sumA[0]*invTaps), (half)(sumA[1]*invTaps), (half)(sumA[2]*invTaps),
            (half)(sumB[0]*invTaps), (half)(sumB[1]*invTaps), (half)(sumB[2]*invTaps),
            (half)(sumFA[0]*invTaps), (half)(sumFA[1]*invTaps)
        );
        dst[1] = (half8_v)(
            (half)(sumFA[2]*invTaps), (half)(sumFA[3]*invTaps),
            (half)(sumFB[0]*invTaps), (half)(sumFB[1]*invTaps),
            (half)(sumFB[2]*invTaps), (half)(sumFB[3]*invTaps),
            (half)tVal, (half)0.0f
        );
    } else {
        float invS = invTaps / (float)scale;
        global half8_v* dst = (global half8_v*)(packOut + ((eye * h + y) * w + x) * 32);
        dst[0] = (half8_v)(
            (half)(sumA[0]*invTaps), (half)(sumA[1]*invTaps), (half)(sumA[2]*invTaps),
            (half)(sumB[0]*invTaps), (half)(sumB[1]*invTaps), (half)(sumB[2]*invTaps),
            (half)(sumFA[0]*invTaps), (half)(sumFA[1]*invTaps)
        );
        dst[1] = (half8_v)(
            (half)(sumFA[2]*invTaps), (half)(sumFA[3]*invTaps),
            (half)(sumFB[0]*invTaps), (half)(sumFB[1]*invTaps),
            (half)(sumFB[2]*invTaps), (half)(sumFB[3]*invTaps),
            (half)tVal, (half)(sumMk*invTaps)
        );
        dst[2] = (half8_v)(
            (half)(sumFeat[0]*invTaps), (half)(sumFeat[1]*invTaps),
            (half)(sumFeat[2]*invTaps), (half)(sumFeat[3]*invTaps),
            (half)(sumFeat[4]*invTaps), (half)(sumFeat[5]*invTaps),
            (half)(sumFeat[6]*invTaps), (half)(sumFeat[7]*invTaps)
        );
        dst[3] = (half8_v)(
            (half)(sumFl[0]*invS), (half)(sumFl[1]*invS),
            (half)(sumFl[2]*invS), (half)(sumFl[3]*invS),
            (half)0.0f, (half)0.0f, (half)0.0f, (half)0.0f
        );
    }
}

kernel void up_acc_f16(
    global const half* pyr0,
    global const half* pyr1,
    global const half* pyr2,
    global const half* pyr3,
    global const half* pyr4,
    global half* flowTex,
    global half* maskTex,
    int W, int H, int rowPitchHalfs,
    int blockCount,
    int sc0, int sc1, int sc2, int sc3, int sc4,
    int lastBlockCh
) {
    int X = (int)(__builtin_amdgcn_workgroup_id_x() * 16 + __builtin_amdgcn_workitem_id_x());
    int Y = (int)(__builtin_amdgcn_workgroup_id_y() * 8 + __builtin_amdgcn_workitem_id_y());
    int eye = (int)__builtin_amdgcn_workgroup_id_z();
    if (X >= W || Y >= H) return;

    float fl[4] = {0, 0, 0, 0};
    float mk = 0.0f;
    float dummy[8];

    if (blockCount >= 1) expandLevelHip(pyr0, W, H, sc0, (blockCount == 1) ? lastBlockCh : 13, eye, X, Y, fl, &mk, dummy, blockCount == 1, 0);
    if (blockCount >= 2) expandLevelHip(pyr1, W, H, sc1, (blockCount == 2) ? lastBlockCh : 13, eye, X, Y, fl, &mk, dummy, blockCount == 2, 0);
    if (blockCount >= 3) expandLevelHip(pyr2, W, H, sc2, (blockCount == 3) ? lastBlockCh : 13, eye, X, Y, fl, &mk, dummy, blockCount == 3, 0);
    if (blockCount >= 4) expandLevelHip(pyr3, W, H, sc3, (blockCount == 4) ? lastBlockCh : 13, eye, X, Y, fl, &mk, dummy, blockCount == 4, 0);
    if (blockCount >= 5) expandLevelHip(pyr4, W, H, sc4, (blockCount == 5) ? lastBlockCh : 13, eye, X, Y, fl, &mk, dummy, blockCount == 5, 0);

    int off = Y * rowPitchHalfs + (eye * W + X) * 4;
    *((global half4_v*)(flowTex + off)) = (half4_v)((half)fl[0], (half)fl[1], (half)fl[2], (half)fl[3]);
    *((global half4_v*)(maskTex + off)) = (half4_v)((half)mk, (half)0.0f, (half)0.0f, (half)0.0f);
}
