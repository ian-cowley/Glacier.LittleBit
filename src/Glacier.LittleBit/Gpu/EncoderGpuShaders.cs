namespace Glacier.LittleBit.Gpu;

/// <summary>
/// HLSL <c>cs_5_0</c> compute shaders for GPU-accelerated model encoding:
/// 16x16 tiled matrix multiplication (Randomized SVD &amp; Joint-ITQ), column scaling, and LittleBit-2 residual subtraction.
/// </summary>
public static class EncoderGpuShaders
{
    /// <summary>
    /// Computes <c>C = op(A) * op(B)</c> (when <c>subtract_mode == 0</c>) or
    /// <c>C = C - op(A) * op(B)</c> (when <c>subtract_mode == 1</c>) on row-major FP32 matrices.
    /// </summary>
    public const string TiledGemm = @"
cbuffer Params : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint transA;
    uint transB;
    uint subtract_mode;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer B : register(t1);
RWByteAddressBuffer C : register(u0);

groupshared float s_A[16][16];
groupshared float s_B[16][16];

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint row = gid.y * 16u + gtid.y;
    uint col = gid.x * 16u + gtid.x;
    uint ty = gtid.y;
    uint tx = gtid.x;

    float acc = 0.0f;
    uint num_tiles = (K + 15u) >> 4;

    for (uint t = 0u; t < num_tiles; t++)
    {
        uint kA = t * 16u + tx;
        if (row < M && kA < K)
        {
            uint a_idx = (transA == 0u) ? (row * K + kA) : (kA * M + row);
            s_A[ty][tx] = asfloat(A.Load(a_idx * 4u));
        }
        else
        {
            s_A[ty][tx] = 0.0f;
        }

        uint kB = t * 16u + ty;
        if (kB < K && col < N)
        {
            uint b_idx = (transB == 0u) ? (kB * N + col) : (col * K + kB);
            s_B[ty][tx] = asfloat(B.Load(b_idx * 4u));
        }
        else
        {
            s_B[ty][tx] = 0.0f;
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint i = 0u; i < 16u; i++)
        {
            acc += s_A[ty][i] * s_B[i][tx];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (row < M && col < N)
    {
        uint c_addr = (row * N + col) * 4u;
        if (subtract_mode != 0u)
        {
            float prev = asfloat(C.Load(c_addr));
            C.Store(c_addr, asuint(prev - acc));
        }
        else
        {
            C.Store(c_addr, asuint(acc));
        }
    }
}
";

    /// <summary>
    /// Scales every column j of row-major matrix W[rows, cols] by scales[j] in-place.
    /// </summary>
    public const string ColScaleF32 = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
};

ByteAddressBuffer scales : register(t0);
RWByteAddressBuffer W : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    uint total = rows * cols;
    if (idx >= total) return;

    uint c = idx % cols;
    float s = asfloat(scales.Load(c * 4u));
    float w = asfloat(W.Load(idx * 4u));
    W.Store(idx * 4u, asuint(w * s));
}
";

    /// <summary>
    /// Unpacks <c>U_mat[i, k] = h[i] * ell[k] * sign(U[i, k])</c> from a packed LittleBit2Path buffer.
    /// </summary>
    public const string UnpackLtb2U = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint rank;
    uint u_stride_u32;
    uint u_bits_off;
    uint row_scales_off;
    uint latent_scales_off;
};

ByteAddressBuffer path_buf : register(t0);
RWByteAddressBuffer u_mat : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    uint total = rows * rank;
    if (idx >= total) return;

    uint i = idx / rank;
    uint k = idx % rank;

    uint word = path_buf.Load(u_bits_off + (i * u_stride_u32 + (k >> 5u)) * 4u);
    uint bit = (word >> (k & 31u)) & 1u;
    uint sign_mask = (bit ^ 1u) << 31;

    uint h_pair = path_buf.Load(row_scales_off + ((i >> 1u) * 4u));
    float h_i = ((i & 1u) == 0u) ? f16tof32(h_pair & 0xFFFFu) : f16tof32(h_pair >> 16);

    uint l_pair = path_buf.Load(latent_scales_off + ((k >> 1u) * 4u));
    float l_k = ((k & 1u) == 0u) ? f16tof32(l_pair & 0xFFFFu) : f16tof32(l_pair >> 16);

    float mag = h_i * l_k;
    u_mat.Store(idx * 4u, asuint(mag) ^ sign_mask);
}
";

    /// <summary>
    /// Unpacks <c>V_mat[k, j] = g[j] * sign(V[k, j])</c> from a packed LittleBit2Path buffer.
    /// </summary>
    public const string UnpackLtb2V = @"
cbuffer Params : register(b0)
{
    uint rank;
    uint cols;
    uint v_stride_u32;
    uint v_bits_off;
    uint col_scales_off;
};

ByteAddressBuffer path_buf : register(t0);
RWByteAddressBuffer v_mat : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    uint total = rank * cols;
    if (idx >= total) return;

    uint k = idx / cols;
    uint j = idx % cols;

    uint word = path_buf.Load(v_bits_off + (k * v_stride_u32 + (j >> 5u)) * 4u);
    uint bit = (word >> (j & 31u)) & 1u;
    uint sign_mask = (bit ^ 1u) << 31;

    uint g_pair = path_buf.Load(col_scales_off + ((j >> 1u) * 4u));
    float g_j = ((j & 1u) == 0u) ? f16tof32(g_pair & 0xFFFFu) : f16tof32(g_pair >> 16);

    v_mat.Store(idx * 4u, asuint(g_j) ^ sign_mask);
}
";

    /// <summary>
    /// Computes <c>G = 1.5 * I - 0.5 * G</c> in-place for <c>r x r</c> row-major matrix <c>G</c>
    /// during GPU Newton-Schulz polar orthogonalization.
    /// </summary>
    public const string NewtonSchulzPrep = @"
cbuffer Params : register(b0)
{
    uint r;
};

RWByteAddressBuffer G : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    uint total = r * r;
    if (idx >= total) return;

    uint row = idx / r;
    uint col = idx % r;
    float val = asfloat(G.Load(idx * 4u));
    float target = (row == col) ? 1.5f : 0.0f;
    G.Store(idx * 4u, asuint(target - 0.5f * val));
}
";

    /// <summary>
    /// Zeroes <c>count</c> 32-bit uint words in <c>buf</c> inside an active command list.
    /// </summary>
    public const string ZeroU32 = @"
cbuffer Params : register(b0)
{
    uint count;
    uint grid_stride;
};

RWByteAddressBuffer buf : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < count; i += grid_stride)
        buf.Store(i * 4u, 0u);
}
";

    /// <summary>
    /// Grid-stride column scaling <c>W[r, c] *= scales[c]</c> (safe for any matrix size).
    /// </summary>
    public const string ColScaleStridedF32 = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint grid_stride;
};

ByteAddressBuffer scales : register(t0);
RWByteAddressBuffer W : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = rows * cols;
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        uint c = idx % cols;
        float s = asfloat(scales.Load(c * 4u));
        float w = asfloat(W.Load(idx * 4u));
        W.Store(idx * 4u, asuint(w * s));
    }
}
";

    /// <summary>
    /// Register-blocked 64x64 strided FP32 GEMM (<c>cs_5_0</c>) with alignment-guarded 128-bit Load4/Store4:
    /// <c>op_mode == 0: C = alpha * op(A) * op(B)</c>,
    /// <c>op_mode == 1: C -= alpha * op(A) * op(B)</c>,
    /// <c>op_mode == 2: C += alpha * op(A) * op(B)</c>.
    /// </summary>
    public const string TiledGemmStrided64 = @"
cbuffer Params : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldb;
    uint ldc;
    uint offA;
    uint offB;
    uint offC;
    uint transA;
    uint transB;
    uint op_mode;
    uint alpha_bits;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer B : register(t1);
RWByteAddressBuffer C : register(u0);

groupshared float s_A[16][68];
groupshared float s_B[16][68];

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint ty = gtid.y;
    uint tx = gtid.x;
    uint tid = ty * 16u + tx;

    float acc[4][4];
    [unroll]
    for (uint i = 0u; i < 4u; i++)
        [unroll]
        for (uint j = 0u; j < 4u; j++)
            acc[i][j] = 0.0f;

    uint num_tiles = (K + 15u) >> 4;
    bool aAligned = ((offA & 3u) == 0u) && ((lda & 3u) == 0u);
    bool bAligned = ((offB & 3u) == 0u) && ((ldb & 3u) == 0u);

    for (uint t = 0u; t < num_tiles; t++)
    {
        if (transA == 0u)
        {
            uint rowA = gid.y * 64u + (tid >> 2u);
            uint kA = t * 16u + (tid & 3u) * 4u;
            uint localM = tid >> 2u;
            uint localK = (tid & 3u) * 4u;
            if (aAligned && rowA < M && kA + 3u < K)
            {
                float4 v = asfloat(A.Load4((offA + rowA * lda + kA) * 4u));
                s_A[localK + 0u][localM] = v.x;
                s_A[localK + 1u][localM] = v.y;
                s_A[localK + 2u][localM] = v.z;
                s_A[localK + 3u][localM] = v.w;
            }
            else
            {
                [unroll]
                for (uint e = 0u; e < 4u; e++)
                {
                    uint kk = kA + e;
                    bool ok = (rowA < M && kk < K);
                    uint safeOff = ok ? (offA + rowA * lda + kk) : 0u;
                    s_A[localK + e][localM] = ok ? asfloat(A.Load(safeOff * 4u)) : 0.0f;
                }
            }
        }
        else
        {
            uint kA = t * 16u + (tid >> 4u);
            uint rowA = gid.y * 64u + (tid & 15u) * 4u;
            uint localK = tid >> 4u;
            uint localM = (tid & 15u) * 4u;
            if (aAligned && kA < K && rowA + 3u < M)
            {
                float4 v = asfloat(A.Load4((offA + kA * lda + rowA) * 4u));
                s_A[localK][localM + 0u] = v.x;
                s_A[localK][localM + 1u] = v.y;
                s_A[localK][localM + 2u] = v.z;
                s_A[localK][localM + 3u] = v.w;
            }
            else
            {
                [unroll]
                for (uint e = 0u; e < 4u; e++)
                {
                    uint rr = rowA + e;
                    bool ok = (kA < K && rr < M);
                    uint safeOff = ok ? (offA + kA * lda + rr) : 0u;
                    s_A[localK][localM + e] = ok ? asfloat(A.Load(safeOff * 4u)) : 0.0f;
                }
            }
        }

        if (transB == 0u)
        {
            uint kB = t * 16u + (tid >> 4u);
            uint colB = gid.x * 64u + (tid & 15u) * 4u;
            uint localK = tid >> 4u;
            uint localN = (tid & 15u) * 4u;
            if (bAligned && kB < K && colB + 3u < N)
            {
                float4 v = asfloat(B.Load4((offB + kB * ldb + colB) * 4u));
                s_B[localK][localN + 0u] = v.x;
                s_B[localK][localN + 1u] = v.y;
                s_B[localK][localN + 2u] = v.z;
                s_B[localK][localN + 3u] = v.w;
            }
            else
            {
                [unroll]
                for (uint e = 0u; e < 4u; e++)
                {
                    uint cc = colB + e;
                    bool ok = (kB < K && cc < N);
                    uint safeOff = ok ? (offB + kB * ldb + cc) : 0u;
                    s_B[localK][localN + e] = ok ? asfloat(B.Load(safeOff * 4u)) : 0.0f;
                }
            }
        }
        else
        {
            uint colB = gid.x * 64u + (tid >> 2u);
            uint kB = t * 16u + (tid & 3u) * 4u;
            uint localN = tid >> 2u;
            uint localK = (tid & 3u) * 4u;
            if (bAligned && colB < N && kB + 3u < K)
            {
                float4 v = asfloat(B.Load4((offB + colB * ldb + kB) * 4u));
                s_B[localK + 0u][localN] = v.x;
                s_B[localK + 1u][localN] = v.y;
                s_B[localK + 2u][localN] = v.z;
                s_B[localK + 3u][localN] = v.w;
            }
            else
            {
                [unroll]
                for (uint e = 0u; e < 4u; e++)
                {
                    uint kk = kB + e;
                    bool ok = (colB < N && kk < K);
                    uint safeOff = ok ? (offB + colB * ldb + kk) : 0u;
                    s_B[localK + e][localN] = ok ? asfloat(B.Load(safeOff * 4u)) : 0.0f;
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint kk = 0u; kk < 16u; kk++)
        {
            float a0 = s_A[kk][ty * 4u + 0u];
            float a1 = s_A[kk][ty * 4u + 1u];
            float a2 = s_A[kk][ty * 4u + 2u];
            float a3 = s_A[kk][ty * 4u + 3u];

            float b0 = s_B[kk][tx * 4u + 0u];
            float b1 = s_B[kk][tx * 4u + 1u];
            float b2 = s_B[kk][tx * 4u + 2u];
            float b3 = s_B[kk][tx * 4u + 3u];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    float alpha = asfloat(alpha_bits);
    uint c0 = gid.x * 64u + tx * 4u;
    bool canVecC = ((offC & 3u) == 0u) && ((ldc & 3u) == 0u) && (c0 + 3u < N);

    [unroll]
    for (uint rOff = 0u; rOff < 4u; rOff++)
    {
        uint r = gid.y * 64u + ty * 4u + rOff;
        if (r >= M) continue;

        float4 res = alpha * float4(acc[rOff][0], acc[rOff][1], acc[rOff][2], acc[rOff][3]);
        if (canVecC)
        {
            uint addr = (offC + r * ldc + c0) * 4u;
            if (op_mode == 1u)
                res = asfloat(C.Load4(addr)) - res;
            else if (op_mode == 2u)
                res = asfloat(C.Load4(addr)) + res;
            C.Store4(addr, asuint(res));
        }
        else
        {
            float vals[4] = { res.x, res.y, res.z, res.w };
            [unroll]
            for (uint cOff = 0u; cOff < 4u; cOff++)
            {
                uint cc = c0 + cOff;
                if (cc >= N) continue;
                uint addr = (offC + r * ldc + cc) * 4u;
                float outV = vals[cOff];
                if (op_mode == 1u)
                    outV = asfloat(C.Load(addr)) - outV;
                else if (op_mode == 2u)
                    outV = asfloat(C.Load(addr)) + outV;
                C.Store(addr, asuint(outV));
            }
        }
    }
}
";

    /// <summary>
    /// Register-blocked 32x32 strided FP32 GEMM (<c>cs_5_0</c>) for small/medium matrices and blocked Cholesky panels.
    /// </summary>
    public const string TiledGemmStrided32 = @"
cbuffer Params : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldb;
    uint ldc;
    uint offA;
    uint offB;
    uint offC;
    uint transA;
    uint transB;
    uint op_mode;
    uint alpha_bits;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer B : register(t1);
RWByteAddressBuffer C : register(u0);

groupshared float s_A[16][36];
groupshared float s_B[16][36];

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint ty = gtid.y;
    uint tx = gtid.x;
    uint tid = ty * 16u + tx;

    float acc[2][2];
    acc[0][0] = 0.0f; acc[0][1] = 0.0f;
    acc[1][0] = 0.0f; acc[1][1] = 0.0f;

    uint num_tiles = (K + 15u) >> 4;
    bool aAligned = ((offA & 3u) == 0u) && ((lda & 3u) == 0u);
    bool bAligned = ((offB & 3u) == 0u) && ((ldb & 3u) == 0u);

    for (uint t = 0u; t < num_tiles; t++)
    {
        if (tid < 128u)
        {
            if (transA == 0u)
            {
                uint rowA = gid.y * 32u + (tid >> 2u);
                uint kA = t * 16u + (tid & 3u) * 4u;
                uint localM = tid >> 2u;
                uint localK = (tid & 3u) * 4u;
                if (aAligned && rowA < M && kA + 3u < K)
                {
                    float4 v = asfloat(A.Load4((offA + rowA * lda + kA) * 4u));
                    s_A[localK + 0u][localM] = v.x;
                    s_A[localK + 1u][localM] = v.y;
                    s_A[localK + 2u][localM] = v.z;
                    s_A[localK + 3u][localM] = v.w;
                }
                else
                {
                    [unroll]
                    for (uint e = 0u; e < 4u; e++)
                    {
                        uint kk = kA + e;
                        bool ok = (rowA < M && kk < K);
                        uint safeOff = ok ? (offA + rowA * lda + kk) : 0u;
                        s_A[localK + e][localM] = ok ? asfloat(A.Load(safeOff * 4u)) : 0.0f;
                    }
                }
            }
            else
            {
                uint kA = t * 16u + (tid >> 3u);
                uint rowA = gid.y * 32u + (tid & 7u) * 4u;
                uint localK = tid >> 3u;
                uint localM = (tid & 7u) * 4u;
                if (aAligned && kA < K && rowA + 3u < M)
                {
                    float4 v = asfloat(A.Load4((offA + kA * lda + rowA) * 4u));
                    s_A[localK][localM + 0u] = v.x;
                    s_A[localK][localM + 1u] = v.y;
                    s_A[localK][localM + 2u] = v.z;
                    s_A[localK][localM + 3u] = v.w;
                }
                else
                {
                    [unroll]
                    for (uint e = 0u; e < 4u; e++)
                    {
                        uint rr = rowA + e;
                        bool ok = (kA < K && rr < M);
                        uint safeOff = ok ? (offA + kA * lda + rr) : 0u;
                        s_A[localK][localM + e] = ok ? asfloat(A.Load(safeOff * 4u)) : 0.0f;
                    }
                }
            }
        }
        else
        {
            uint tid2 = tid - 128u;
            if (transB == 0u)
            {
                uint kB = t * 16u + (tid2 >> 3u);
                uint colB = gid.x * 32u + (tid2 & 7u) * 4u;
                uint localK = tid2 >> 3u;
                uint localN = (tid2 & 7u) * 4u;
                if (bAligned && kB < K && colB + 3u < N)
                {
                    float4 v = asfloat(B.Load4((offB + kB * ldb + colB) * 4u));
                    s_B[localK][localN + 0u] = v.x;
                    s_B[localK][localN + 1u] = v.y;
                    s_B[localK][localN + 2u] = v.z;
                    s_B[localK][localN + 3u] = v.w;
                }
                else
                {
                    [unroll]
                    for (uint e = 0u; e < 4u; e++)
                    {
                        uint cc = colB + e;
                        bool ok = (kB < K && cc < N);
                        uint safeOff = ok ? (offB + kB * ldb + cc) : 0u;
                        s_B[localK][localN + e] = ok ? asfloat(B.Load(safeOff * 4u)) : 0.0f;
                    }
                }
            }
            else
            {
                uint colB = gid.x * 32u + (tid2 >> 2u);
                uint kB = t * 16u + (tid2 & 3u) * 4u;
                uint localN = tid2 >> 2u;
                uint localK = (tid2 & 3u) * 4u;
                if (bAligned && colB < N && kB + 3u < K)
                {
                    float4 v = asfloat(B.Load4((offB + colB * ldb + kB) * 4u));
                    s_B[localK + 0u][localN] = v.x;
                    s_B[localK + 1u][localN] = v.y;
                    s_B[localK + 2u][localN] = v.z;
                    s_B[localK + 3u][localN] = v.w;
                }
                else
                {
                    [unroll]
                    for (uint e = 0u; e < 4u; e++)
                    {
                        uint kk = kB + e;
                        bool ok = (colB < N && kk < K);
                        uint safeOff = ok ? (offB + colB * ldb + kk) : 0u;
                        s_B[localK + e][localN] = ok ? asfloat(B.Load(safeOff * 4u)) : 0.0f;
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint kk = 0u; kk < 16u; kk++)
        {
            float a0 = s_A[kk][ty * 2u + 0u];
            float a1 = s_A[kk][ty * 2u + 1u];
            float b0 = s_B[kk][tx * 2u + 0u];
            float b1 = s_B[kk][tx * 2u + 1u];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    float alpha = asfloat(alpha_bits);
    [unroll]
    for (uint rOff = 0u; rOff < 2u; rOff++)
    {
        uint r = gid.y * 32u + ty * 2u + rOff;
        if (r >= M) continue;
        [unroll]
        for (uint cOff = 0u; cOff < 2u; cOff++)
        {
            uint c = gid.x * 32u + tx * 2u + cOff;
            if (c >= N) continue;
            uint addr = (offC + r * ldc + c) * 4u;
            float outV = alpha * acc[rOff][cOff];
            if (op_mode == 1u)
                outV = asfloat(C.Load(addr)) - outV;
            else if (op_mode == 2u)
                outV = asfloat(C.Load(addr)) + outV;
            C.Store(addr, asuint(outV));
        }
    }
}
";

    /// <summary>
    /// Computes maximum diagonal magnitude of <c>k x k</c> matrix <c>G</c> into <c>outMax[0]</c>.
    /// </summary>
    public const string MaxDiagF32 = @"
cbuffer Params : register(b0)
{
    uint k;
    uint ldg;
};

ByteAddressBuffer G : register(t0);
RWByteAddressBuffer outMax : register(u0);

groupshared float s_max[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float mx = 0.0f;
    for (uint i = tid; i < k; i += 256u)
    {
        float v = asfloat(G.Load((i * ldg + i) * 4u));
        if (!isfinite(v)) { mx = 1.#INF; break; }
        mx = max(mx, abs(v));
    }
    s_max[tid] = mx;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_max[tid] = max(s_max[tid], s_max[tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) outMax.Store(0u, asuint(s_max[0]));
}
";

    /// <summary>
    /// Adds a scalar shift to the diagonal of <c>k x k</c> matrix <c>G</c> in-place.
    /// </summary>
    public const string ApplyShiftDiagonal = @"
cbuffer Params : register(b0)
{
    uint k;
    uint ldg;
    uint shift_bits;
};

RWByteAddressBuffer G : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= k) return;
    uint addr = (id.x * ldg + id.x) * 4u;
    G.Store(addr, asuint(asfloat(G.Load(addr)) + asfloat(shift_bits)));
}
";

    /// <summary>
    /// Zeroes the strictly lower triangle of <c>k x k</c> matrix <c>R</c>.
    /// </summary>
    public const string ZeroLowerTriangle = @"
cbuffer Params : register(b0)
{
    uint k;
    uint ldr;
    uint grid_stride;
};

RWByteAddressBuffer R : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = k * k;
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        uint r = idx / k;
        uint c = idx % k;
        if (r > c)
            R.Store((r * ldr + c) * 4u, 0u);
    }
}
";

    /// <summary>
    /// Copies a <c>rows x cols</c> submatrix from <c>src</c> to <c>dst</c> with arbitrary element offsets and strides.
    /// </summary>
    public const string CopySubmatrixF32 = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint srcLd;
    uint dstLd;
    uint srcOff;
    uint dstOff;
    uint grid_stride;
};

ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = rows * cols;
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        uint r = idx / cols;
        uint c = idx % cols;
        dst.Store((dstOff + r * dstLd + c) * 4u, src.Load((srcOff + r * srcLd + c) * 4u));
    }
}
";

    /// <summary>
    /// Factors a <c>&lt;=32x32</c> diagonal block of <c>G</c> into upper-triangular <c>R</c> (<c>R^T R = G</c>)
    /// and computes its inverse <c>RInv</c> in 8.25 KiB <c>groupshared</c>. Sets <c>status[0]=1</c> if non-SPD.
    /// </summary>
    public const string CholeskyDiagBlock32 = @"
cbuffer Params : register(b0)
{
    uint k;
    uint j0;
    uint ldg;
    uint ldr;
    uint ldi;
};

ByteAddressBuffer dMaxDiag : register(t0);
ByteAddressBuffer G : register(t1);
RWByteAddressBuffer R : register(u0);
RWByteAddressBuffer RInv : register(u1);
RWByteAddressBuffer status : register(u2);

groupshared float s_R[32][33];
groupshared float s_Inv[32][33];
groupshared uint s_fail;
groupshared float s_thresh;

[numthreads(32, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint b = min(32u, k - j0);

    if (tid == 0u)
    {
        float md = asfloat(dMaxDiag.Load(0u));
        s_thresh = (!isfinite(md) || md <= 0.0f) ? 1.0f : max(1e-12f * md, 1e-24f);
        s_fail = (!isfinite(md) || md <= 0.0f) ? 1u : 0u;
    }

    if (tid < b)
    {
        for (uint r = 0u; r < b; r++)
        {
            s_R[r][tid] = asfloat(G.Load(((j0 + r) * ldg + (j0 + tid)) * 4u));
            s_Inv[r][tid] = 0.0f;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u; i < b; i++)
    {
        if (tid == 0u && s_fail == 0u)
        {
            float sum = s_R[i][i];
            for (uint p = 0u; p < i; p++)
                sum -= s_R[p][i] * s_R[p][i];
            if (!isfinite(sum) || sum <= s_thresh)
            {
                s_fail = 1u;
                s_R[i][i] = 1.0f;
            }
            else
            {
                s_R[i][i] = sqrt(sum);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_fail == 0u && tid > i && tid < b)
        {
            float dotVal = 0.0f;
            for (uint p = 0u; p < i; p++)
                dotVal += s_R[p][i] * s_R[p][tid];
            s_R[i][tid] = (s_R[i][tid] - dotVal) / s_R[i][i];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (s_fail == 0u && tid < b)
    {
        s_Inv[tid][tid] = 1.0f / s_R[tid][tid];
        for (int r = (int)tid - 1; r >= 0; r--)
        {
            float sum = 0.0f;
            for (uint p = (uint)r + 1u; p <= tid; p++)
                sum += s_R[(uint)r][p] * s_Inv[p][tid];
            s_Inv[(uint)r][tid] = -sum / s_R[(uint)r][(uint)r];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (s_fail != 0u)
    {
        if (tid == 0u) status.Store(0u, 1u);
    }
    else if (tid < b)
    {
        for (uint r = 0u; r < b; r++)
        {
            R.Store(((j0 + r) * ldr + (j0 + tid)) * 4u, asuint(r <= tid ? s_R[r][tid] : 0.0f));
            RInv.Store(((j0 + r) * ldi + (j0 + tid)) * 4u, asuint(r <= tid ? s_Inv[r][tid] : 0.0f));
        }
    }
}
";

    /// <summary>
    /// GPU MGS2 step 1: computes dot products <c>dots[i] = dot(A[:, i], A[:, j])</c> for <c>i = 0..j-1</c>.
    /// </summary>
    public const string Mgs2Dots = @"
cbuffer Params : register(b0)
{
    uint m;
    uint k;
    uint j;
};

ByteAddressBuffer A : register(t0);
RWByteAddressBuffer dots : register(u0);

groupshared float s_dot[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint i = gid.x;
    uint tid = gtid.x;
    float sum = 0.0f;
    for (uint r = tid; r < m; r += 256u)
    {
        uint off = r * k;
        sum += asfloat(A.Load((off + i) * 4u)) * asfloat(A.Load((off + j) * 4u));
    }
    s_dot[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_dot[tid] += s_dot[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) dots.Store(i * 4u, asuint(s_dot[0]));
}
";

    /// <summary>
    /// GPU MGS2 step 2: orthogonalizes column <c>j</c> of <c>A</c> against columns <c>0..j-1</c> and optionally accumulates into <c>R</c>.
    /// </summary>
    public const string Mgs2Axpy = @"
cbuffer Params : register(b0)
{
    uint m;
    uint k;
    uint j;
    uint accumR;
};

ByteAddressBuffer dots : register(t0);
RWByteAddressBuffer A : register(u0);
RWByteAddressBuffer R : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint r = id.x;
    if (r < m)
    {
        uint off = r * k;
        float val = asfloat(A.Load((off + j) * 4u));
        for (uint i = 0u; i < j; i++)
        {
            float d = asfloat(dots.Load(i * 4u));
            val -= d * asfloat(A.Load((off + i) * 4u));
        }
        A.Store((off + j) * 4u, asuint(val));
    }
    if (accumR != 0u && r < j)
    {
        uint rAddr = (r * k + j) * 4u;
        R.Store(rAddr, asuint(asfloat(R.Load(rAddr)) + asfloat(dots.Load(r * 4u))));
    }
}
";

    /// <summary>
    /// GPU MGS2 step 3: computes norm of column <c>j</c> of <c>A</c>, scales it if non-zero, or signals <c>status[0]=1</c>.
    /// </summary>
    public const string Mgs2NormAndScale = @"
cbuffer Params : register(b0)
{
    uint m;
    uint k;
    uint j;
    uint writeR;
};

RWByteAddressBuffer A : register(u0);
RWByteAddressBuffer R : register(u1);
RWByteAddressBuffer status : register(u2);

groupshared float s_sum[256];
groupshared float s_invNorm;

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float sum = 0.0f;
    for (uint r = tid; r < m; r += 256u)
    {
        float v = asfloat(A.Load((r * k + j) * 4u));
        sum += v * v;
    }
    s_sum[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        float nrm = sqrt(s_sum[0]);
        if (!isfinite(nrm) || nrm <= 1e-7f)
        {
            s_invNorm = 0.0f;
            status.Store(0u, 1u);
            if (writeR != 0u) R.Store((j * k + j) * 4u, 0u);
        }
        else
        {
            s_invNorm = 1.0f / nrm;
            if (writeR != 0u) R.Store((j * k + j) * 4u, asuint(nrm));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float inv = s_invNorm;
    if (inv > 0.0f)
    {
        for (uint r = tid; r < m; r += 256u)
        {
            uint addr = (r * k + j) * 4u;
            A.Store(addr, asuint(asfloat(A.Load(addr)) * inv));
        }
    }
}
";

    /// <summary>
    /// Injects canonical unit vector <c>e_{unit_idx}</c> into column <c>j</c> of <c>A [m x k]</c>.
    /// </summary>
    public const string Mgs2InjectCanonical = @"
cbuffer Params : register(b0)
{
    uint m;
    uint k;
    uint j;
    uint unit_idx;
};

RWByteAddressBuffer A : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint r = id.x;
    if (r >= m) return;
    A.Store((r * k + j) * 4u, asuint(r == unit_idx ? 1.0f : 0.0f));
}
";

    /// <summary>
    /// Thresholds <c>ZR</c> into <c>B_sign</c> (<c>+1/-1</c>) and atomically counts changed signs into <c>diff_count</c>.
    /// </summary>
    public const string ItqSignAndDiffCount = @"
cbuffer Params : register(b0)
{
    uint total_elems;
    uint check_diff;
    uint grid_stride;
};

ByteAddressBuffer ZR : register(t0);
RWByteAddressBuffer B_sign : register(u0);
RWByteAddressBuffer diff_count : register(u1);

groupshared uint s_diff[256];

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint local_diff = 0u;

    if ((total_elems & 3u) == 0u)
    {
        uint totalVecs = total_elems >> 2u;
        for (uint vecIdx = id.x; vecIdx < totalVecs; vecIdx += grid_stride)
        {
            uint addr = vecIdx * 16u;
            float4 z = asfloat(ZR.Load4(addr));
            float4 ns = float4(
                z.x >= 0.0f ? 1.0f : -1.0f,
                z.y >= 0.0f ? 1.0f : -1.0f,
                z.z >= 0.0f ? 1.0f : -1.0f,
                z.w >= 0.0f ? 1.0f : -1.0f);
            if (check_diff != 0u)
            {
                float4 os = asfloat(B_sign.Load4(addr));
                local_diff += (os.x != ns.x) ? 1u : 0u;
                local_diff += (os.y != ns.y) ? 1u : 0u;
                local_diff += (os.z != ns.z) ? 1u : 0u;
                local_diff += (os.w != ns.w) ? 1u : 0u;
            }
            B_sign.Store4(addr, asuint(ns));
        }
    }
    else
    {
        for (uint idx = id.x; idx < total_elems; idx += grid_stride)
        {
            uint addr = idx * 4u;
            float z = asfloat(ZR.Load(addr));
            float ns = z >= 0.0f ? 1.0f : -1.0f;
            if (check_diff != 0u)
            {
                float os = asfloat(B_sign.Load(addr));
                if (os != ns) local_diff += 1u;
            }
            B_sign.Store(addr, asuint(ns));
        }
    }

    s_diff[tid] = local_diff;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_diff[tid] += s_diff[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && s_diff[0] > 0u)
        diff_count.InterlockedAdd(0u, s_diff[0]);
}
";

    /// <summary>
    /// Computes per-row abs sum + frobSq (<c>gid.y == 0</c>) and per-col abs sum (<c>gid.y == 1</c>) of <c>M [r x r]</c>.
    /// </summary>
    public const string PolarRowColAbsReduce = @"
cbuffer Params : register(b0)
{
    uint r;
};

ByteAddressBuffer M : register(t0);
RWByteAddressBuffer rowSums : register(u0);
RWByteAddressBuffer colSums : register(u1);
RWByteAddressBuffer frobRows : register(u2);
RWByteAddressBuffer status : register(u3);

groupshared float s_abs[256];
groupshared float s_sq[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint idx = gid.x;
    uint tid = gtid.x;
    float sumA = 0.0f;
    float sumSq = 0.0f;
    uint bad = 0u;

    if (gid.y == 0u)
    {
        uint rowOff = idx * r;
        for (uint j = tid; j < r; j += 256u)
        {
            float v = asfloat(M.Load((rowOff + j) * 4u));
            if (!isfinite(v)) bad = 1u;
            float av = abs(v);
            sumA += av;
            sumSq += av * av;
        }
        if (bad != 0u) status.Store(0u, 1u);
    }
    else
    {
        for (uint i = tid; i < r; i += 256u)
        {
            float v = asfloat(M.Load((i * r + idx) * 4u));
            sumA += abs(v);
        }
    }

    s_abs[tid] = sumA;
    s_sq[tid] = sumSq;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_abs[tid] += s_abs[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        if (gid.y == 0u)
        {
            rowSums.Store(idx * 4u, asuint(s_abs[0]));
            frobRows.Store(idx * 4u, asuint(s_sq[0]));
        }
        else
        {
            colSums.Store(idx * 4u, asuint(s_abs[0]));
        }
    }
}
";

    /// <summary>
    /// Computes <c>invScale = 1 / (min(frobNorm, sqrt(oneNorm * infNorm)) * 1.001)</c> on GPU.
    /// </summary>
    public const string PolarComputeInvScale = @"
cbuffer Params : register(b0)
{
    uint r;
};

ByteAddressBuffer rowSums : register(t0);
ByteAddressBuffer colSums : register(t1);
ByteAddressBuffer frobRows : register(t2);
RWByteAddressBuffer status : register(u0);
RWByteAddressBuffer invScaleOut : register(u1);

groupshared float s_inf[256];
groupshared float s_one[256];
groupshared float s_frob[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float mxInf = 0.0f;
    float mxOne = 0.0f;
    float sumF = 0.0f;
    for (uint i = tid; i < r; i += 256u)
    {
        mxInf = max(mxInf, asfloat(rowSums.Load(i * 4u)));
        mxOne = max(mxOne, asfloat(colSums.Load(i * 4u)));
        sumF += asfloat(frobRows.Load(i * 4u));
    }
    s_inf[tid] = mxInf;
    s_one[tid] = mxOne;
    s_frob[tid] = sumF;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_inf[tid] = max(s_inf[tid], s_inf[tid + s]);
            s_one[tid] = max(s_one[tid], s_one[tid + s]);
            s_frob[tid] += s_frob[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        float frobNorm = sqrt(s_frob[0]);
        float bound = min(frobNorm, sqrt(s_one[0] * s_inf[0]));
        if (!isfinite(bound) || bound <= 1e-12f || status.Load(0u) != 0u)
        {
            status.Store(0u, 1u);
            invScaleOut.Store(0u, 0u);
        }
        else
        {
            invScaleOut.Store(0u, asuint(1.0f / (bound * 1.001f)));
        }
    }
}
";

    /// <summary>
    /// Computes <c>X0[j, i] = M[i, j] * invScale</c> via coalesced 16x16 shared-memory transpose.
    /// </summary>
    public const string PolarTransposeScale = @"
cbuffer Params : register(b0)
{
    uint r;
};

ByteAddressBuffer M : register(t0);
ByteAddressBuffer invScaleBuf : register(t1);
RWByteAddressBuffer X0 : register(u0);

groupshared float s_tile[16][17];

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    float invS = asfloat(invScaleBuf.Load(0u));
    uint inRow = gid.y * 16u + gtid.y;
    uint inCol = gid.x * 16u + gtid.x;
    if (inRow < r && inCol < r)
        s_tile[gtid.y][gtid.x] = asfloat(M.Load((inRow * r + inCol) * 4u)) * invS;
    GroupMemoryBarrierWithGroupSync();

    uint outRow = gid.x * 16u + gtid.y;
    uint outCol = gid.y * 16u + gtid.x;
    if (outRow < r && outCol < r)
        X0.Store((outRow * r + outCol) * 4u, asuint(s_tile[gtid.x][gtid.y]));
}
";

    /// <summary>
    /// Computes per-threadgroup Gram error partials for <c>G - I</c> into <c>errOut</c>
    /// (<c>[maxAbsErr_bits, sumSq_bits, nonFiniteFlag]</c> per group, 12 bytes stride).
    /// </summary>
    public const string PolarCheckGramError = @"
cbuffer Params : register(b0)
{
    uint r;
    uint grid_stride;
};

ByteAddressBuffer G : register(t0);
RWByteAddressBuffer errOut : register(u0);

groupshared float s_max[256];
groupshared float s_sumSq[256];
groupshared uint s_nonFin[256];

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint total = r * r;
    float maxErr = 0.0f;
    float sumSq = 0.0f;
    uint nonFin = 0u;
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        uint row = idx / r;
        uint col = idx % r;
        float v = asfloat(G.Load(idx * 4u));
        if (!isfinite(v))
        {
            nonFin = 1u;
        }
        else
        {
            float d = v - (row == col ? 1.0f : 0.0f);
            float ad = abs(d);
            maxErr = max(maxErr, ad);
            sumSq += d * d;
        }
    }
    s_max[tid] = maxErr;
    s_sumSq[tid] = sumSq;
    s_nonFin[tid] = nonFin;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_max[tid] = max(s_max[tid], s_max[tid + s]);
            s_sumSq[tid] += s_sumSq[tid + s];
            s_nonFin[tid] |= s_nonFin[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        uint baseByte = gid.x * 12u;
        errOut.Store(baseByte, asuint(s_max[0]));
        errOut.Store(baseByte + 4u, asuint(s_sumSq[0]));
        errOut.Store(baseByte + 8u, s_nonFin[0]);
    }
}
";

    /// <summary>
    /// Grid-stride version of <c>G = 1.5 * I - 0.5 * G</c> for <c>r x r</c> row-major <c>G</c> (safe for <c>r &gt;= 4096</c>).
    /// </summary>
    public const string NewtonSchulzPrepStrided = @"
cbuffer Params : register(b0)
{
    uint r;
    uint grid_stride;
};

RWByteAddressBuffer G : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = r * r;
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        uint row = idx / r;
        uint col = idx % r;
        float val = asfloat(G.Load(idx * 4u));
        float target = (row == col) ? 1.5f : 0.0f;
        G.Store(idx * 4u, asuint(target - 0.5f * val));
    }
}
";

    /// <summary>
    /// Builds QDWH augmented matrix <c>B = [sqrt(c) * X; I_r]</c> of shape <c>(2*r) x r</c> in row-major layout.
    /// </summary>
    public const string QdwhBuildAugmentedB = @"
cbuffer Params : register(b0)
{
    uint r;
    uint sqrtC_bits;
    uint grid_stride;
};

ByteAddressBuffer X : register(t0);
RWByteAddressBuffer B : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint rr = r * r;
    uint total = rr * 2u;
    float sqrtC = asfloat(sqrtC_bits);
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        if (idx < rr)
        {
            float v = asfloat(X.Load(idx * 4u)) * sqrtC;
            B.Store(idx * 4u, asuint(v));
        }
        else
        {
            uint localIdx = idx - rr;
            uint row = localIdx / r;
            uint col = localIdx % r;
            B.Store(idx * 4u, asuint(row == col ? 1.0f : 0.0f));
        }
    }
}
";

    /// <summary>
    /// Scales <c>X[0..total-1] *= alpha</c> in-place using alignment-guarded 128-bit Load4/Store4.
    /// </summary>
    public const string ScaleF32InPlace = @"
cbuffer Params : register(b0)
{
    uint total;
    uint alpha_bits;
    uint grid_stride;
};

RWByteAddressBuffer X : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float alpha = asfloat(alpha_bits);
    if ((total & 3u) == 0u)
    {
        uint totalVecs = total >> 2u;
        for (uint vecIdx = id.x; vecIdx < totalVecs; vecIdx += grid_stride)
        {
            uint addr = vecIdx * 16u;
            float4 v = asfloat(X.Load4(addr)) * alpha;
            X.Store4(addr, asuint(v));
        }
    }
    else
    {
        for (uint idx = id.x; idx < total; idx += grid_stride)
        {
            uint addr = idx * 4u;
            float v = asfloat(X.Load(addr)) * alpha;
            X.Store(addr, asuint(v));
        }
    }
}
";

    /// <summary>
    /// Packs signs of row-major <c>M[rows, cols]</c> (<c>&gt;= 0 ? 1 : 0</c>) into 32-bit words matching little-endian <c>ulong[]</c>.
    /// </summary>
    public const string PackRowMajorSignBits = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint stride_u32;
    uint grid_stride;
};

ByteAddressBuffer M : register(t0);
RWByteAddressBuffer bits : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint totalWords = rows * stride_u32;
    for (uint idx = id.x; idx < totalWords; idx += grid_stride)
    {
        uint r = idx / stride_u32;
        uint w = idx % stride_u32;
        uint cBase = w * 32u;
        uint mask = 0u;
        if (cBase < cols)
        {
            uint count = min(32u, cols - cBase);
            uint rowOff = r * cols + cBase;
            for (uint b = 0u; b < count; b++)
            {
                if (asfloat(M.Load((rowOff + b) * 4u)) >= 0.0f)
                    mask |= (1u << b);
            }
        }
        bits.Store(idx * 4u, mask);
    }
}
";

    /// <summary>
    /// Initializes <c>v[0..len-1] = rsqrt(len)</c>.
    /// </summary>
    public const string InitInvSqrt = @"
cbuffer Params : register(b0)
{
    uint len;
};

RWByteAddressBuffer v : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < len)
        v.Store(id.x * 4u, asuint(rsqrt((float)len)));
}
";

    /// <summary>
    /// Computes <c>u[i] = sum_j |M[i, j]| * v[j]</c> for Dual-SVID rank-1 power iteration.
    /// </summary>
    public const string AbsGemvNormal = @"
cbuffer Params : register(b0)
{
    uint m;
    uint n;
};

ByteAddressBuffer M : register(t0);
ByteAddressBuffer v : register(t1);
RWByteAddressBuffer u : register(u0);

groupshared float s_red[4][32];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint r = gid.y * 4u + gtid.y;
    uint lane = gtid.x;
    float sum = 0.0f;

    if (r < m)
    {
        uint rowOff = r * n;
        if ((n & 3u) == 0u)
        {
            uint nVec = n >> 2u;
            for (uint jv = lane; jv < nVec; jv += 32u)
            {
                float4 mv = abs(asfloat(M.Load4((rowOff + jv * 4u) * 4u)));
                float4 vv = asfloat(v.Load4(jv * 16u));
                sum += dot(mv, vv);
            }
        }
        else
        {
            for (uint j = lane; j < n; j += 32u)
                sum += abs(asfloat(M.Load((rowOff + j) * 4u))) * asfloat(v.Load(j * 4u));
        }
    }

    s_red[gtid.y][lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 16u) s_red[gtid.y][lane] += s_red[gtid.y][lane + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8u) s_red[gtid.y][lane] += s_red[gtid.y][lane + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4u) s_red[gtid.y][lane] += s_red[gtid.y][lane + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane < 2u) s_red[gtid.y][lane] += s_red[gtid.y][lane + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u && r < m)
        u.Store(r * 4u, asuint(s_red[gtid.y][0] + s_red[gtid.y][1]));
}
";

    /// <summary>
    /// Computes partial column sums <c>vPartials[gid.y, j] = sum_{r in tile} |M[r, j]| * u[r]</c>.
    /// </summary>
    public const string AbsGemvTranspose = @"
cbuffer Params : register(b0)
{
    uint m;
    uint n;
    uint numRowTiles;
};

ByteAddressBuffer M : register(t0);
ByteAddressBuffer u : register(t1);
RWByteAddressBuffer vPartials : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint j = gid.x * 256u + gtid.x;
    if (j >= n) return;

    uint tileSize = (m + numRowTiles - 1u) / numRowTiles;
    uint rStart = gid.y * tileSize;
    uint rEnd = min(m, rStart + tileSize);
    float sum = 0.0f;
    for (uint r = rStart; r < rEnd; r++)
        sum += abs(asfloat(M.Load((r * n + j) * 4u))) * asfloat(u.Load(r * 4u));
    vPartials.Store((gid.y * n + j) * 4u, asuint(sum));
}
";

    /// <summary>
    /// Sums <c>numRowTiles</c> rows of <c>vPartials [numRowTiles x n]</c> into <c>vOut [n]</c>.
    /// </summary>
    public const string ReduceColsPartials = @"
cbuffer Params : register(b0)
{
    uint n;
    uint numRowTiles;
};

ByteAddressBuffer vPartials : register(t0);
RWByteAddressBuffer vOut : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint j = id.x;
    if (j >= n) return;
    float sum = 0.0f;
    for (uint t = 0u; t < numRowTiles; t++)
        sum += asfloat(vPartials.Load((t * n + j) * 4u));
    vOut.Store(j * 4u, asuint(sum));
}
";

    /// <summary>
    /// Single-workgroup vector L2 normalization in-place using 128-bit Load4/Store4 when 16B-aligned.
    /// </summary>
    public const string VecNormalizeScale = @"
cbuffer Params : register(b0)
{
    uint len;
};

RWByteAddressBuffer vec : register(u0);
RWByteAddressBuffer status : register(u1);

groupshared float s_sum[256];
groupshared float s_invNorm;

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float sum = 0.0f;
    if ((len & 3u) == 0u)
    {
        uint nVec = len >> 2u;
        for (uint iv = tid; iv < nVec; iv += 256u)
        {
            float4 v = asfloat(vec.Load4(iv * 16u));
            sum += dot(v, v);
        }
    }
    else
    {
        for (uint i = tid; i < len; i += 256u)
        {
            float v = asfloat(vec.Load(i * 4u));
            sum += v * v;
        }
    }
    s_sum[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        float nrmSq = s_sum[0];
        if (!isfinite(nrmSq) || nrmSq <= 1e-30f)
        {
            s_invNorm = 0.0f;
            status.Store(0u, 1u);
        }
        else
        {
            s_invNorm = rsqrt(nrmSq);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float inv = s_invNorm;
    if ((len & 3u) == 0u)
    {
        uint nVec = len >> 2u;
        for (uint iv = tid; iv < nVec; iv += 256u)
        {
            uint addr = iv * 16u;
            float4 v = asfloat(vec.Load4(addr)) * inv;
            vec.Store4(addr, asuint(v));
        }
    }
    else
    {
        for (uint i = tid; i < len; i += 256u)
            vec.Store(i * 4u, asuint(asfloat(vec.Load(i * 4u)) * inv));
    }
}
";

    /// <summary>
    /// Pass 1 of multi-workgroup vector L2 normalization: computes partial sum-of-squares per group.
    /// </summary>
    public const string VecNormPartials = @"
cbuffer Params : register(b0)
{
    uint len;
    uint grid_stride;
};

ByteAddressBuffer vec : register(t0);
RWByteAddressBuffer partials : register(u0);

groupshared float s_sum[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID)
{
    uint tid = gtid.x;
    float sum = 0.0f;
    if ((len & 3u) == 0u)
    {
        uint nVec = len >> 2u;
        for (uint iv = dtid.x; iv < nVec; iv += grid_stride)
        {
            float4 v = asfloat(vec.Load4(iv * 16u));
            sum += dot(v, v);
        }
    }
    else
    {
        for (uint i = dtid.x; i < len; i += grid_stride)
        {
            float v = asfloat(vec.Load(i * 4u));
            sum += v * v;
        }
    }
    s_sum[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
        partials.Store(gid.x * 4u, asuint(s_sum[0]));
}
";

    /// <summary>
    /// Pass 2 of multi-workgroup vector L2 normalization: reduces partials into invNorm and updates status.
    /// </summary>
    public const string VecNormFinalize = @"
cbuffer Params : register(b0)
{
    uint num_partials;
};

RWByteAddressBuffer partials : register(u0);
RWByteAddressBuffer status : register(u1);

groupshared float s_sum[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float sum = 0.0f;
    for (uint i = tid; i < num_partials; i += 256u)
        sum += asfloat(partials.Load(i * 4u));
    s_sum[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        float nrmSq = s_sum[0];
        float invNorm = 0.0f;
        if (!isfinite(nrmSq) || nrmSq <= 1e-30f)
            status.Store(0u, 1u);
        else
            invNorm = rsqrt(nrmSq);
        partials.Store(0u, asuint(invNorm));
    }
}
";

    /// <summary>
    /// Pass 3 of multi-workgroup vector L2 normalization: scales vec in-place by partials[0].
    /// </summary>
    public const string VecScaleByInvNorm = @"
cbuffer Params : register(b0)
{
    uint len;
    uint grid_stride;
};

ByteAddressBuffer invNormBuf : register(t0);
RWByteAddressBuffer vec : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    float inv = asfloat(invNormBuf.Load(0u));
    if ((len & 3u) == 0u)
    {
        uint nVec = len >> 2u;
        for (uint iv = dtid.x; iv < nVec; iv += grid_stride)
        {
            uint addr = iv * 16u;
            float4 v = asfloat(vec.Load4(addr)) * inv;
            vec.Store4(addr, asuint(v));
        }
    }
    else
    {
        for (uint i = dtid.x; i < len; i += grid_stride)
            vec.Store(i * 4u, asuint(asfloat(vec.Load(i * 4u)) * inv));
    }
}
";

    /// <summary>
    /// Computes <c>s0 = sqrt(max(0, dot(u, tmpU)))</c> and scales both <c>u *= s0</c> and <c>v *= s0</c>.
    /// </summary>
    public const string DotAndScaleDualSvid = @"
cbuffer Params : register(b0)
{
    uint m;
    uint n;
};

ByteAddressBuffer tmpU : register(t0);
RWByteAddressBuffer u : register(u0);
RWByteAddressBuffer v : register(u1);

groupshared float s_dot[256];
groupshared float s_s0;

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float sum = 0.0f;
    for (uint i = tid; i < m; i += 256u)
        sum += asfloat(u.Load(i * 4u)) * asfloat(tmpU.Load(i * 4u));
    s_dot[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_dot[tid] += s_dot[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
        s_s0 = sqrt(max(0.0f, s_dot[0]));
    GroupMemoryBarrierWithGroupSync();
    float s0 = s_s0;
    for (uint i = tid; i < m; i += 256u)
        u.Store(i * 4u, asuint(asfloat(u.Load(i * 4u)) * s0));
    for (uint j = tid; j < n; j += 256u)
        v.Store(j * 4u, asuint(asfloat(v.Load(j * 4u)) * s0));
}
";

    /// <summary>
    /// Elementwise <c>dst[i] = a[i] * b[i]</c>.
    /// </summary>
    public const string VecMulF32 = @"
cbuffer Params : register(b0)
{
    uint len;
};

ByteAddressBuffer a : register(t0);
ByteAddressBuffer b : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < len)
        dst.Store(id.x * 4u, asuint(asfloat(a.Load(id.x * 4u)) * asfloat(b.Load(id.x * 4u))));
}
";

    /// <summary>
    /// Builds <c>Out[i, k] = scaleN[i] * scaleRank[k] * sign(bits[i, k])</c> for both <c>A</c> and <c>Bt</c>.
    /// </summary>
    public const string BuildScaledSignMatrix = @"
cbuffer Params : register(b0)
{
    uint N;
    uint rank;
    uint stride_u32;
    uint grid_stride;
};

ByteAddressBuffer bits : register(t0);
ByteAddressBuffer scaleN : register(t1);
ByteAddressBuffer scaleRank : register(t2);
RWByteAddressBuffer outMat : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = N * rank;
    for (uint idx = id.x; idx < total; idx += grid_stride)
    {
        uint i = idx / rank;
        uint k = idx % rank;

        uint word = bits.Load((i * stride_u32 + (k >> 5u)) * 4u);
        uint bit = (word >> (k & 31u)) & 1u;
        float mag = asfloat(scaleN.Load(i * 4u)) * asfloat(scaleRank.Load(k * 4u));
        outMat.Store(idx * 4u, asuint((bit != 0u) ? mag : -mag));
    }
}
";

    /// <summary>
    /// Generates <c>AdmmCoordDescent</c> shader for a given <c>MAX_RANK</c> groupshared tier (2048 -> ~9.3 KiB, 6144 -> ~25.8 KiB).
    /// </summary>
    public static string CreateAdmmCoordDescentShader(int maxRank)
    {
        int maxWords = (maxRank + 31) / 32;
        return $@"
cbuffer Params : register(b0)
{{
    uint N;
    uint rank;
    uint stride_u32;
}};

ByteAddressBuffer Gram : register(t0);
ByteAddressBuffer Target : register(t1);
RWByteAddressBuffer Bits : register(u0);
RWByteAddressBuffer Scales : register(u1);

groupshared float s_prod[{maxRank}];
groupshared uint s_u_words[{maxWords}];
groupshared float s_red_num[128];
groupshared float s_red_den[128];
groupshared float s_delta;
groupshared uint s_flip;
groupshared float s_hi;

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{{
    uint i = gid.y * 65535u + gid.x;
    if (i >= N) return;
    uint tid = gtid.x;

    for (uint w = tid; w < stride_u32; w += 128u)
        s_u_words[w] = Bits.Load((i * stride_u32 + w) * 4u);
    for (uint p = tid; p < rank; p += 128u)
        s_prod[p] = 0.0f;
    if (tid == 0u)
        s_hi = asfloat(Scales.Load(i * 4u));
    GroupMemoryBarrierWithGroupSync();

    for (uint w = 0u; w < stride_u32; w++)
    {{
        uint word = s_u_words[w];
        uint kBase = w * 32u;
        if (kBase >= rank) break;
        uint kEnd = min(32u, rank - kBase);
        for (uint b = 0u; b < kEnd; b++)
        {{
            uint k = kBase + b;
            float uk = ((word >> b) & 1u) != 0u ? 1.0f : -1.0f;
            uint gRow = k * rank;
            for (uint p = tid; p < rank; p += 128u)
                s_prod[p] += uk * asfloat(Gram.Load((gRow + p) * 4u));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    float hi = s_hi;
    uint targetRow = i * rank;
    for (uint k = 0u; k < rank; k++)
    {{
        if (tid == 0u)
        {{
            if (hi > 1e-12f)
            {{
                uint wIdx = k >> 5u;
                uint bIdx = k & 31u;
                uint word = s_u_words[wIdx];
                uint oldBit = (word >> bIdx) & 1u;
                float oldSign = (oldBit != 0u) ? 1.0f : -1.0f;
                float gkk = asfloat(Gram.Load((k * rank + k) * 4u));
                float tk = asfloat(Target.Load((targetRow + k) * 4u));
                float predOther = s_prod[k] - oldSign * gkk;
                float score = tk - hi * predOther;
                uint newBit = (score >= 0.0f) ? 1u : 0u;
                if (newBit != oldBit)
                {{
                    s_u_words[wIdx] = word ^ (1u << bIdx);
                    s_delta = (newBit != 0u) ? 2.0f : -2.0f;
                }}
                else
                {{
                    s_delta = 0.0f;
                }}
            }}
            else
            {{
                s_delta = 0.0f;
            }}
        }}
        GroupMemoryBarrierWithGroupSync();

        float d = s_delta;
        if (d != 0.0f)
        {{
            uint gRow = k * rank;
            for (uint p = tid; p < rank; p += 128u)
                s_prod[p] += d * asfloat(Gram.Load((gRow + p) * 4u));
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    float localNum = 0.0f;
    float localDen = 0.0f;
    uint tRow = i * rank;
    for (uint k = tid; k < rank; k += 128u)
    {{
        uint bit = (s_u_words[k >> 5u] >> (k & 31u)) & 1u;
        float uk = (bit != 0u) ? 1.0f : -1.0f;
        localNum += uk * asfloat(Target.Load((tRow + k) * 4u));
        localDen += uk * s_prod[k];
    }}
    s_red_num[tid] = localNum;
    s_red_den[tid] = localDen;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 64u; s > 0u; s >>= 1u)
    {{
        if (tid < s)
        {{
            s_red_num[tid] += s_red_num[tid + s];
            s_red_den[tid] += s_red_den[tid + s];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0u)
    {{
        s_flip = 0u;
        if (s_red_den[0] > 1e-18f)
        {{
            float hNew = s_red_num[0] / s_red_den[0];
            if (hNew < 0.0f)
            {{
                hNew = -hNew;
                s_flip = 1u;
            }}
            Scales.Store(i * 4u, asuint(hNew));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    uint flip = s_flip;
    for (uint w = tid; w < stride_u32; w += 128u)
    {{
        uint word = s_u_words[w];
        if (flip != 0u) word = ~word;
        uint kBase = w * 32u;
        if (kBase >= rank)
            word = 0u;
        else if (kBase + 32u > rank)
            word &= ((1u << (rank - kBase)) - 1u);
        Bits.Store((i * stride_u32 + w) * 4u, word);
    }}
}}
";
    }

    /// <summary>
    /// Global-scratch fallback ADMM coordinate descent kernel for <c>rank &gt; 6144</c>.
    /// </summary>
    public const string AdmmCoordDescentGlobal = @"
cbuffer Params : register(b0)
{
    uint N;
    uint rank;
    uint stride_u32;
    uint row_offset;
    uint k_start;
    uint k_count;
    uint mode;
};

ByteAddressBuffer Gram : register(t0);
ByteAddressBuffer Target : register(t1);
RWByteAddressBuffer Bits : register(u0);
RWByteAddressBuffer Scales : register(u1);
RWByteAddressBuffer ScratchProd : register(u2);

groupshared float s_prod[4096];
groupshared uint s_u_words[128];
groupshared float s_red_num[128];
groupshared float s_red_den[128];
groupshared float s_tk[128];
groupshared float s_gkk[128];
groupshared float s_delta;
groupshared uint s_flip;
groupshared float s_hi;

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint i = row_offset + gid.y * 65535u + gid.x;
    if (i >= N) return;
    uint tid = gtid.x;

    if (mode == 0u)
    {
        uint wStart = k_start >> 5u;
        uint wCount = (k_count + 31u) >> 5u;
        for (uint w = tid; w < wCount; w += 128u)
            s_u_words[w] = Bits.Load((i * stride_u32 + wStart + w) * 4u);

        uint prodBase = i * rank + k_start;
        if ((prodBase & 3u) == 0u)
        {
            uint pVec = k_count & ~3u;
            for (uint p = tid * 4u; p < pVec; p += 512u)
            {
                float4 pv = asfloat(ScratchProd.Load4((prodBase + p) * 4u));
                s_prod[p + 0u] = pv.x;
                s_prod[p + 1u] = pv.y;
                s_prod[p + 2u] = pv.z;
                s_prod[p + 3u] = pv.w;
            }
            for (uint pt = pVec + tid; pt < k_count; pt += 128u)
                s_prod[pt] = asfloat(ScratchProd.Load((prodBase + pt) * 4u));
        }
        else
        {
            for (uint p = tid; p < k_count; p += 128u)
                s_prod[p] = asfloat(ScratchProd.Load((prodBase + p) * 4u));
        }

        if (tid == 0u)
            s_hi = asfloat(Scales.Load(i * 4u));
        GroupMemoryBarrierWithGroupSync();

        float hi = s_hi;
        uint targetRow = i * rank;
        for (uint kk = 0u; kk < k_count; kk++)
        {
            if ((kk & 127u) == 0u)
            {
                uint kkOff = kk + tid;
                if (kkOff < k_count)
                {
                    uint kPref = k_start + kkOff;
                    s_tk[tid] = asfloat(Target.Load((targetRow + kPref) * 4u));
                    s_gkk[tid] = asfloat(Gram.Load((kPref * rank + kPref) * 4u));
                }
                GroupMemoryBarrierWithGroupSync();
            }

            uint k = k_start + kk;
            if (tid == 0u)
            {
                if (hi > 1e-12f)
                {
                    uint wIdx = kk >> 5u;
                    uint bIdx = kk & 31u;
                    uint word = s_u_words[wIdx];
                    uint oldBit = (word >> bIdx) & 1u;
                    float oldSign = (oldBit != 0u) ? 1.0f : -1.0f;
                    float gkk = s_gkk[kk & 127u];
                    float tk = s_tk[kk & 127u];
                    float predOther = s_prod[kk] - oldSign * gkk;
                    float score = tk - hi * predOther;
                    uint newBit = (score >= 0.0f) ? 1u : 0u;
                    if (newBit != oldBit)
                    {
                        s_u_words[wIdx] = word ^ (1u << bIdx);
                        s_delta = (newBit != 0u) ? 2.0f : -2.0f;
                    }
                    else
                    {
                        s_delta = 0.0f;
                    }
                }
                else
                {
                    s_delta = 0.0f;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            float d = s_delta;
            if (d != 0.0f)
            {
                uint gRow = k * rank + k_start;
                if ((gRow & 3u) == 0u)
                {
                    uint kVec = k_count & ~3u;
                    for (uint p = tid * 4u; p < kVec; p += 512u)
                    {
                        float4 gv = asfloat(Gram.Load4((gRow + p) * 4u));
                        s_prod[p + 0u] += d * gv.x;
                        s_prod[p + 1u] += d * gv.y;
                        s_prod[p + 2u] += d * gv.z;
                        s_prod[p + 3u] += d * gv.w;
                    }
                    for (uint pt = kVec + tid; pt < k_count; pt += 128u)
                        s_prod[pt] += d * asfloat(Gram.Load((gRow + pt) * 4u));
                }
                else
                {
                    for (uint p = tid; p < k_count; p += 128u)
                        s_prod[p] += d * asfloat(Gram.Load((gRow + p) * 4u));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        for (uint w2 = tid; w2 < wCount; w2 += 128u)
        {
            uint word = s_u_words[w2];
            uint kBase = k_start + w2 * 32u;
            if (kBase >= rank)
                word = 0u;
            else if (kBase + 32u > rank)
                word &= ((1u << (rank - kBase)) - 1u);
            Bits.Store((i * stride_u32 + wStart + w2) * 4u, word);
        }
        return;
    }

    float localNum = 0.0f;
    float localDen = 0.0f;
    uint tRow = i * rank;
    uint prodRow = i * rank;
    for (uint k = tid; k < rank; k += 128u)
    {
        uint word = Bits.Load((i * stride_u32 + (k >> 5u)) * 4u);
        uint bit = (word >> (k & 31u)) & 1u;
        float uk = (bit != 0u) ? 1.0f : -1.0f;
        localNum += uk * asfloat(Target.Load((tRow + k) * 4u));
        localDen += uk * asfloat(ScratchProd.Load((prodRow + k) * 4u));
    }
    s_red_num[tid] = localNum;
    s_red_den[tid] = localDen;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_red_num[tid] += s_red_num[tid + s];
            s_red_den[tid] += s_red_den[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
        s_flip = 0u;
        if (s_red_den[0] > 1e-18f)
        {
            float hNew = s_red_num[0] / s_red_den[0];
            if (hNew < 0.0f)
            {
                hNew = -hNew;
                s_flip = 1u;
            }
            Scales.Store(i * 4u, asuint(hNew));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint flip = s_flip;
    for (uint w = tid; w < stride_u32; w += 128u)
    {
        uint wAddr = (i * stride_u32 + w) * 4u;
        uint word = Bits.Load(wAddr);
        if (flip != 0u) word = ~word;
        uint kBase = w * 32u;
        if (kBase >= rank)
            word = 0u;
        else if (kBase + 32u > rank)
            word &= ((1u << (rank - kBase)) - 1u);
        Bits.Store(wAddr, word);
    }
}
";

    /// <summary>
    /// Computes geometric-mean balanced scale multipliers <c>(alpha, beta, gamma)</c> into <c>dBalance[0..2]</c>.
    /// </summary>
    public const string ComputeScaleBalanceFactors = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint rank;
};

ByteAddressBuffer H : register(t0);
ByteAddressBuffer G : register(t1);
ByteAddressBuffer Ell : register(t2);
RWByteAddressBuffer dBalance : register(u0);

groupshared float s_h[256];
groupshared float s_g[256];
groupshared float s_l[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float mxH = 0.0f;
    float mxG = 0.0f;
    float mxL = 0.0f;
    for (uint i = tid; i < rows; i += 256u) mxH = max(mxH, asfloat(H.Load(i * 4u)));
    for (uint j = tid; j < cols; j += 256u) mxG = max(mxG, asfloat(G.Load(j * 4u)));
    for (uint k = tid; k < rank; k += 256u) mxL = max(mxL, asfloat(Ell.Load(k * 4u)));
    s_h[tid] = mxH;
    s_g[tid] = mxG;
    s_l[tid] = mxL;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_h[tid] = max(s_h[tid], s_h[tid + s]);
            s_g[tid] = max(s_g[tid], s_g[tid + s]);
            s_l[tid] = max(s_l[tid], s_l[tid + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
        float maxH = s_h[0];
        float maxG = s_g[0];
        float maxL = s_l[0];
        if (maxH > 1e-30f && maxL > 1e-30f && maxG > 1e-30f)
        {
            float logC = (log(maxH) + log(maxL) + log(maxG)) / 3.0f;
            float c = exp(logC);
            float alpha = c / maxH;
            float beta = c / maxG;
            float gamma = 1.0f / (alpha * beta);
            dBalance.Store(0u, asuint(alpha));
            dBalance.Store(4u, asuint(beta));
            dBalance.Store(8u, asuint(gamma));
        }
        else
        {
            dBalance.Store(0u, 0u);
            dBalance.Store(4u, 0u);
            dBalance.Store(8u, 0u);
        }
    }
}
";

    /// <summary>
    /// Quantizes scale vector <c>src[i]</c> with <c>dBalance[balIdx]</c> through FP16 rounding <c>f16tof32(f32tof16(clamp(...)))</c>.
    /// </summary>
    public const string QuantizeScalesFp16 = @"
cbuffer Params : register(b0)
{
    uint len;
    uint balIdx;
};

ByteAddressBuffer src : register(t0);
ByteAddressBuffer dBalance : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= len) return;
    float mult = asfloat(dBalance.Load(balIdx * 4u));
    float val = clamp(asfloat(src.Load(id.x * 4u)) * mult, 0.0f, 65504.0f);
    float q = f16tof32(f32tof16(val));
    dst.Store(id.x * 4u, asuint(q));
}
";

    /// <summary>
    /// Transposes symmetric packed <c>vtBits [cols x u_stride_u32]</c> into <c>vBits [rank x v_stride_u32]</c>.
    /// </summary>
    public const string TransposePackBits = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint rank;
    uint u_stride_u32;
    uint v_stride_u32;
};

ByteAddressBuffer vtBits : register(t0);
RWByteAddressBuffer vBits : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    uint totalWords = rank * v_stride_u32;
    if (idx >= totalWords) return;

    uint k = idx / v_stride_u32;
    uint wj = idx % v_stride_u32;
    uint jBase = wj * 32u;
    uint mask = 0u;
    if (jBase < cols)
    {
        uint count = min(32u, cols - jBase);
        uint kWord = k >> 5u;
        uint kBit = k & 31u;
        for (uint b = 0u; b < count; b++)
        {
            uint j = jBase + b;
            uint srcWord = vtBits.Load((j * u_stride_u32 + kWord) * 4u);
            if (((srcWord >> kBit) & 1u) != 0u)
                mask |= (1u << b);
        }
    }
    vBits.Store(idx * 4u, mask);
}
";

    /// <summary>
    /// Direct cancellation-free tiled Frobenius error squared: computes <c>sum (W - A * Bt^T)^2</c> per 64x64 group
    /// into <c>dPartialSums[numGroups]</c> with zero <c>[rows x cols]</c> allocation.
    /// </summary>
    public const string FusedFrobeniusErrorSq = @"
cbuffer Params : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint numGroupsX;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer Bt : register(t1);
ByteAddressBuffer W : register(t2);
RWByteAddressBuffer dPartialSums : register(u0);

groupshared float s_A[16][68];
groupshared float s_B[16][68];
groupshared float s_err[256];

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint ty = gtid.y;
    uint tx = gtid.x;
    uint tid = ty * 16u + tx;

    float acc[4][4];
    [unroll]
    for (uint i = 0u; i < 4u; i++)
        [unroll]
        for (uint j = 0u; j < 4u; j++)
            acc[i][j] = 0.0f;

    uint num_tiles = (K + 15u) >> 4;
    bool aAligned = (K & 3u) == 0u;
    bool bAligned = (K & 3u) == 0u;

    for (uint t = 0u; t < num_tiles; t++)
    {
        uint rowA = gid.y * 64u + (tid >> 2u);
        uint kA = t * 16u + (tid & 3u) * 4u;
        uint localM = tid >> 2u;
        uint localKA = (tid & 3u) * 4u;
        if (aAligned && rowA < M && kA + 3u < K)
        {
            float4 va = asfloat(A.Load4((rowA * K + kA) * 4u));
            s_A[localKA + 0u][localM] = va.x;
            s_A[localKA + 1u][localM] = va.y;
            s_A[localKA + 2u][localM] = va.z;
            s_A[localKA + 3u][localM] = va.w;
        }
        else
        {
            [unroll]
            for (uint e = 0u; e < 4u; e++)
            {
                uint kk = kA + e;
                bool ok = (rowA < M && kk < K);
                uint safeOff = ok ? (rowA * K + kk) : 0u;
                s_A[localKA + e][localM] = ok ? asfloat(A.Load(safeOff * 4u)) : 0.0f;
            }
        }

        uint colB = gid.x * 64u + (tid >> 2u);
        uint kB = t * 16u + (tid & 3u) * 4u;
        uint localN = tid >> 2u;
        uint localKB = (tid & 3u) * 4u;
        if (bAligned && colB < N && kB + 3u < K)
        {
            float4 vb = asfloat(Bt.Load4((colB * K + kB) * 4u));
            s_B[localKB + 0u][localN] = vb.x;
            s_B[localKB + 1u][localN] = vb.y;
            s_B[localKB + 2u][localN] = vb.z;
            s_B[localKB + 3u][localN] = vb.w;
        }
        else
        {
            [unroll]
            for (uint e = 0u; e < 4u; e++)
            {
                uint kk = kB + e;
                bool ok = (colB < N && kk < K);
                uint safeOff = ok ? (colB * K + kk) : 0u;
                s_B[localKB + e][localN] = ok ? asfloat(Bt.Load(safeOff * 4u)) : 0.0f;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint kk = 0u; kk < 16u; kk++)
        {
            float a0 = s_A[kk][ty * 4u + 0u];
            float a1 = s_A[kk][ty * 4u + 1u];
            float a2 = s_A[kk][ty * 4u + 2u];
            float a3 = s_A[kk][ty * 4u + 3u];

            float b0 = s_B[kk][tx * 4u + 0u];
            float b1 = s_B[kk][tx * 4u + 1u];
            float b2 = s_B[kk][tx * 4u + 2u];
            float b3 = s_B[kk][tx * 4u + 3u];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    float localErr = 0.0f;
    uint c0 = gid.x * 64u + tx * 4u;
    bool canVecW = ((N & 3u) == 0u) && (c0 + 3u < N);

    [unroll]
    for (uint rOff = 0u; rOff < 4u; rOff++)
    {
        uint r = gid.y * 64u + ty * 4u + rOff;
        if (r >= M) continue;
        if (canVecW)
        {
            float4 wv = asfloat(W.Load4((r * N + c0) * 4u));
            float4 diff = wv - float4(acc[rOff][0], acc[rOff][1], acc[rOff][2], acc[rOff][3]);
            localErr += dot(diff, diff);
        }
        else
        {
            float hats[4] = { acc[rOff][0], acc[rOff][1], acc[rOff][2], acc[rOff][3] };
            [unroll]
            for (uint cOff = 0u; cOff < 4u; cOff++)
            {
                uint cc = c0 + cOff;
                if (cc >= N) continue;
                float d = asfloat(W.Load((r * N + cc) * 4u)) - hats[cOff];
                localErr += d * d;
            }
        }
    }

    s_err[tid] = localErr;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_err[tid] += s_err[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
        dPartialSums.Store((gid.y * numGroupsX + gid.x) * 4u, asuint(s_err[0]));
}
";

    /// <summary>
    /// Computes partial sum-of-squares of <c>buf[0..total-1]</c> into <c>dPartialSums[numGroups]</c>.
    /// </summary>
    public const string SumSquaresF32 = @"
cbuffer Params : register(b0)
{
    uint total;
    uint grid_stride;
};

ByteAddressBuffer buf : register(t0);
RWByteAddressBuffer dPartialSums : register(u0);

groupshared float s_sum[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    float sum = 0.0f;

    if ((total & 3u) == 0u)
    {
        uint totalVecs = total >> 2u;
        for (uint vIdx = gid.x * 256u + tid; vIdx < totalVecs; vIdx += grid_stride)
        {
            float4 v = asfloat(buf.Load4(vIdx * 16u));
            sum += dot(v, v);
        }
    }
    else
    {
        for (uint idx = gid.x * 256u + tid; idx < total; idx += grid_stride)
        {
            float v = asfloat(buf.Load(idx * 4u));
            sum += v * v;
        }
    }

    s_sum[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
        dPartialSums.Store(gid.x * 4u, asuint(s_sum[0]));
}
";
}
