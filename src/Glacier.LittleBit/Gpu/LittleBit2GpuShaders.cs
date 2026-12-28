namespace Glacier.LittleBit.Gpu;

/// <summary>
/// HLSL <c>cs_5_0</c> compute shaders for multiplication-free LittleBit-2 binary-factorized GEMV
/// and GPU-aligned Q8_0 / Q4_0 GEMV and embedding lookups.
/// Compatible with NVIDIA (RTX 4060/3060) and AMD RDNA (890M/680M) under D3D12.
/// </summary>
public static class LittleBit2GpuShaders
{
    /// <summary>
    /// Stage 1 LittleBit-2 GEMV:
    /// <c>Z[k] = ell[k] * sum_{j=0..cols-1} sign(V_bit[k, j]) * (g[j] * X[j])</c>.
    /// Bit polarity matches <c>Glacier.Quant.Kernels.LittleBit2Quantizer</c>: bit 1 = +1, bit 0 = -1.
    /// </summary>
    public const string Ltb2Stage1Gemv = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint rank;
    uint v_stride_u32;
    uint v_bits_off;
    uint col_scales_off;
    uint latent_scales_off;
    uint row_offset;
    uint reserved0;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer z : register(u1);

groupshared float s_red[128];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint k = row_offset + gid.x * 4u + row_in_grp;

    float acc = 0.0f;
    if (k < rank)
    {
        uint row_byte = v_bits_off + k * v_stride_u32 * 4u;
        for (uint w = 0u; w < v_stride_u32; w += 4u)
        {
            uint v_word = layer_buf.Load(row_byte + (w + (lane_id >> 3u)) * 4u);
            uint bits4 = (v_word >> ((lane_id & 7u) * 4u)) & 0xFu;
            uint j_base = w * 32u + lane_id * 4u;

            if (j_base + 3u < cols)
            {
                float4 x4 = asfloat(x.Load4(j_base * 4u));
                uint2 g2 = layer_buf.Load2(col_scales_off + (j_base >> 1u) * 4u);
                acc += asfloat(asuint(x4.x * f16tof32(g2.x & 0xFFFFu)) ^ (((bits4 & 1u) ^ 1u) << 31));
                acc += asfloat(asuint(x4.y * f16tof32(g2.x >> 16))      ^ (((bits4 & 2u) ^ 2u) << 30));
                acc += asfloat(asuint(x4.z * f16tof32(g2.y & 0xFFFFu)) ^ (((bits4 & 4u) ^ 4u) << 29));
                acc += asfloat(asuint(x4.w * f16tof32(g2.y >> 16))      ^ (((bits4 & 8u) ^ 8u) << 28));
            }
            else if (j_base < cols)
            {
                [unroll]
                for (uint t = 0u; t < 4u; t++)
                {
                    uint j = j_base + t;
                    [branch] if (j < cols)
                    {
                        float x_val = asfloat(x.Load(j * 4u));
                        uint g_pair = layer_buf.Load(col_scales_off + ((j >> 1u) * 4u));
                        float g_val = ((j & 1u) == 0u) ? f16tof32(g_pair & 0xFFFFu) : f16tof32(g_pair >> 16);
                        uint sm1 = (((bits4 >> t) & 1u) ^ 1u) << 31;
                        acc += asfloat(asuint(x_val * g_val) ^ sm1);
                    }
                }
            }
        }
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    [branch] if (k < rank && lane_id == 0u)
    {
        uint l_pair = layer_buf.Load(latent_scales_off + ((k >> 1u) * 4u));
        float ell_k = ((k & 1u) == 0u) ? f16tof32(l_pair & 0xFFFFu) : f16tof32(l_pair >> 16);
        z.Store(k * 4u, asuint(s_red[row_in_grp * 32u] * ell_k));
    }
}
";

    /// <summary>
    /// Stage 2 LittleBit-2 GEMV:
    /// <c>Y[i] (+)= h[i] * sum_{k=0..rank-1} sign(U_bit[i, k]) * Z[k] (+ bias[i])</c>.
    /// <c>flags</c>: bit 0 = accumulate into Y, bit 1 = add bias.
    /// </summary>
    public const string Ltb2Stage2Gemv = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint rank;
    uint u_stride_u32;
    uint u_bits_off;
    uint row_scales_off;
    uint flags;
    uint row_offset;
    uint bias_off;
};

ByteAddressBuffer layer_buf : register(t0);
ByteAddressBuffer bias_buf : register(t1);
RWByteAddressBuffer z : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_red[128];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint i = row_offset + gid.x * 4u + row_in_grp;

    float acc = 0.0f;
    if (i < rows)
    {
        uint row_byte = u_bits_off + i * u_stride_u32 * 4u;
        for (uint w = 0u; w < u_stride_u32; w += 4u)
        {
            uint u_word = layer_buf.Load(row_byte + (w + (lane_id >> 3u)) * 4u);
            uint bits4 = (u_word >> ((lane_id & 7u) * 4u)) & 0xFu;
            uint k_base = w * 32u + lane_id * 4u;

            if (k_base + 3u < rank)
            {
                float4 z4 = asfloat(z.Load4(k_base * 4u));
                acc += asfloat(asuint(z4.x) ^ (((bits4 & 1u) ^ 1u) << 31));
                acc += asfloat(asuint(z4.y) ^ (((bits4 & 2u) ^ 2u) << 30));
                acc += asfloat(asuint(z4.z) ^ (((bits4 & 4u) ^ 4u) << 29));
                acc += asfloat(asuint(z4.w) ^ (((bits4 & 8u) ^ 8u) << 28));
            }
            else if (k_base < rank)
            {
                [unroll]
                for (uint t = 0u; t < 4u; t++)
                {
                    uint k = k_base + t;
                    if (k < rank)
                    {
                        float z_val = asfloat(z.Load(k * 4u));
                        uint sm1 = (((bits4 >> t) & 1u) ^ 1u) << 31;
                        acc += asfloat(asuint(z_val) ^ sm1);
                    }
                }
            }
        }
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    [branch] if (i < rows && lane_id == 0u)
    {
        uint h_pair = layer_buf.Load(row_scales_off + ((i >> 1u) * 4u));
        float h_i = ((i & 1u) == 0u) ? f16tof32(h_pair & 0xFFFFu) : f16tof32(h_pair >> 16);
        float val = s_red[row_in_grp * 32u] * h_i;
        [branch] if ((flags & 2u) != 0u)
        {
            val += asfloat(bias_buf.Load(bias_off + i * 4u));
        }
        [branch] if ((flags & 1u) != 0u)
        {
            val += asfloat(y.Load(i * 4u));
        }
        y.Store(i * 4u, asuint(val));
    }
}
";

    /// <summary>
    /// Matrix-vector multiplication for 4-byte aligned Q8_0Aligned weights (36 bytes per 32 elements: FP32 scale + 32 int8s).
    /// </summary>
    public const string Q8_0AlignedGemv = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint rows;
    uint blocks_per_row;
    uint row_offset;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_red[128];
groupshared uint s_q8[4][36];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint row = row_offset + gid.x * 4u + row_in_grp;

    float acc = 0.0f;
    uint row_bytes = blocks_per_row * 36u;
    uint row_base = row * row_bytes;

    if ((blocks_per_row & 3u) == 0u)
    {
        for (uint b = 0u; b < blocks_per_row; b += 4u)
        {
            if (row < rows && lane_id < 9u)
            {
                uint4 w4 = W.Load4(row_base + b * 36u + lane_id * 16u);
                uint base_w = lane_id * 4u;
                s_q8[row_in_grp][base_w + 0u] = w4.x;
                s_q8[row_in_grp][base_w + 1u] = w4.y;
                s_q8[row_in_grp][base_w + 2u] = w4.z;
                s_q8[row_in_grp][base_w + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            if (row < rows)
            {
                uint blk_in_4 = lane_id >> 3u;
                uint elem_grp = lane_id & 7u;
                uint blk_word = blk_in_4 * 9u;
                float d = asfloat(s_q8[row_in_grp][blk_word]);
                uint qw = s_q8[row_in_grp][blk_word + 1u + elem_grp];

                int q0 = (int)((qw & 0xFFu) ^ 0x80u) - 128;
                int q1 = (int)(((qw >> 8u) & 0xFFu) ^ 0x80u) - 128;
                int q2 = (int)(((qw >> 16u) & 0xFFu) ^ 0x80u) - 128;
                int q3 = (int)(((qw >> 24u) & 0xFFu) ^ 0x80u) - 128;

                uint col = b * 32u + lane_id * 4u;
                if (col + 3u < cols)
                {
                    float4 x4 = asfloat(x.Load4(col * 4u));
                    acc += d * ((x4.x * (float)q0 + x4.y * (float)q1) + (x4.z * (float)q2 + x4.w * (float)q3));
                }
                else if (col < cols)
                {
                    [branch] if (col < cols)      acc += d * (float)q0 * asfloat(x.Load(col * 4u));
                    [branch] if (col + 1u < cols) acc += d * (float)q1 * asfloat(x.Load((col + 1u) * 4u));
                    [branch] if (col + 2u < cols) acc += d * (float)q2 * asfloat(x.Load((col + 2u) * 4u));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    else
    {
        if (row < rows)
        {
            for (uint b = 0u; b < blocks_per_row; b++)
            {
                uint col = b * 32u + lane_id;
                if (col < cols)
                {
                    uint blk_addr = row_base + b * 36u;
                    float d = asfloat(W.Load(blk_addr));
                    uint word = W.Load(blk_addr + 4u + ((lane_id >> 2u) * 4u));
                    uint shift = (lane_id & 3u) * 8u;
                    int q = (int)(((word >> shift) & 0xFFu) ^ 0x80u) - 128;
                    acc += d * (float)q * asfloat(x.Load(col * 4u));
                }
            }
        }
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    if (row < rows && lane_id == 0u)
    {
        y.Store(row * 4u, asuint(s_red[row_in_grp * 32u]));
    }
}
";

    /// <summary>
    /// Matrix-vector multiplication for 4-byte aligned Q4_0Aligned weights (20 bytes per 32 elements: FP32 scale + 16 packed bytes).
    /// </summary>
    public const string Q4_0AlignedGemv = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint rows;
    uint blocks_per_row;
    uint row_offset;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_red[128];
groupshared uint s_q4[4][20];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint row = row_offset + gid.x * 4u + row_in_grp;

    float acc = 0.0f;
    uint row_bytes = blocks_per_row * 20u;
    uint row_base = row * row_bytes;

    if ((blocks_per_row & 3u) == 0u)
    {
        for (uint b = 0u; b < blocks_per_row; b += 4u)
        {
            if (row < rows && lane_id < 5u)
            {
                uint4 w4 = W.Load4(row_base + b * 20u + lane_id * 16u);
                uint base_w = lane_id * 4u;
                s_q4[row_in_grp][base_w + 0u] = w4.x;
                s_q4[row_in_grp][base_w + 1u] = w4.y;
                s_q4[row_in_grp][base_w + 2u] = w4.z;
                s_q4[row_in_grp][base_w + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            if (row < rows)
            {
                uint blk_in_4 = lane_id >> 3u;
                uint elem_grp = lane_id & 7u;
                uint blk_word = blk_in_4 * 5u;
                float d = asfloat(s_q4[row_in_grp][blk_word]);
                uint pw = s_q4[row_in_grp][blk_word + (elem_grp & 3u) + 1u];
                uint nib_shift = (elem_grp >= 4u) ? 4u : 0u;

                int q0 = (int)((pw >> (0u + nib_shift)) & 0xFu) - 8;
                int q1 = (int)((pw >> (8u + nib_shift)) & 0xFu) - 8;
                int q2 = (int)((pw >> (16u + nib_shift)) & 0xFu) - 8;
                int q3 = (int)((pw >> (24u + nib_shift)) & 0xFu) - 8;

                uint col = b * 32u + lane_id * 4u;
                if (col + 3u < cols)
                {
                    float4 x4 = asfloat(x.Load4(col * 4u));
                    acc += d * ((x4.x * (float)q0 + x4.y * (float)q1) + (x4.z * (float)q2 + x4.w * (float)q3));
                }
                else if (col < cols)
                {
                    [branch] if (col < cols)      acc += d * (float)q0 * asfloat(x.Load(col * 4u));
                    [branch] if (col + 1u < cols) acc += d * (float)q1 * asfloat(x.Load((col + 1u) * 4u));
                    [branch] if (col + 2u < cols) acc += d * (float)q2 * asfloat(x.Load((col + 2u) * 4u));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    else
    {
        if (row < rows)
        {
            uint l = lane_id & 15u;
            uint word_idx = l >> 2u;
            uint shift = ((l & 3u) * 8u) + ((lane_id >= 16u) ? 4u : 0u);

            for (uint b = 0u; b < blocks_per_row; b++)
            {
                uint col = b * 32u + lane_id;
                if (col < cols)
                {
                    uint blk_addr = row_base + b * 20u;
                    float d = asfloat(W.Load(blk_addr));
                    uint word = W.Load(blk_addr + 4u + word_idx * 4u);
                    int q = (int)((word >> shift) & 0xFu) - 8;
                    acc += d * (float)q * asfloat(x.Load(col * 4u));
                }
            }
        }
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    if (row < rows && lane_id == 0u)
    {
        y.Store(row * 4u, asuint(s_red[row_in_grp * 32u]));
    }
}
";

    public const string EmbedLookupQ8_0Aligned = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint token_id;
    uint blocks_per_row;
    uint reserved0;
};

ByteAddressBuffer embd : register(t0);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x;
    if (col >= cols) return;

    uint b = col >> 5u;
    uint elem = col & 31u;
    uint blk_addr = token_id * (blocks_per_row * 36u) + b * 36u;
    float d = asfloat(embd.Load(blk_addr));
    uint word = embd.Load(blk_addr + 4u + ((elem >> 2u) * 4u));
    uint shift = (elem & 3u) * 8u;
    int q = (int)(((word >> shift) & 0xFFu) ^ 0x80u) - 128;
    dst.Store(col * 4u, asuint(d * (float)q));
}
";

    public const string EmbedLookupQ4_0Aligned = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint token_id;
    uint blocks_per_row;
    uint reserved0;
};

ByteAddressBuffer embd : register(t0);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x;
    if (col >= cols) return;

    uint b = col >> 5u;
    uint elem = col & 31u;
    uint l = elem & 15u;
    uint blk_addr = token_id * (blocks_per_row * 20u) + b * 20u;
    float d = asfloat(embd.Load(blk_addr));
    uint word = embd.Load(blk_addr + 4u + ((l >> 2u) * 4u));
    uint shift = ((l & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
    int q = (int)((word >> shift) & 0xFu) - 8;
    dst.Store(col * 4u, asuint(d * (float)q));
}
";

    /// <summary>
    /// Fused Stage 1 LittleBit-2 GEMV for Primary + optional Residual path in a single dispatch.
    /// Primary writes <c>Z[0 .. rank_p - 1]</c>, Residual writes <c>Z[z_res_float_off .. z_res_float_off + rank_r - 1]</c>.
    /// </summary>
    public const string Ltb2Stage1FusedGemv = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint rank_p;
    uint v_stride_u32_p;
    uint v_bits_off_p;
    uint col_scales_off_p;
    uint latent_scales_off_p;
    uint rank_r;
    uint v_stride_u32_r;
    uint v_bits_off_r;
    uint col_scales_off_r;
    uint latent_scales_off_r;
    uint z_res_float_off;
    uint row_offset;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer z : register(u1);

groupshared float s_red[128];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint total_rank = rank_p + rank_r;
    uint k_total = row_offset + gid.x * 4u + row_in_grp;

    bool is_res = (k_total >= rank_p);
    uint k_local = is_res ? (k_total - rank_p) : k_total;

    float acc = 0.0f;
    if (k_total < total_rank)
    {
        uint v_stride_u32 = is_res ? v_stride_u32_r : v_stride_u32_p;
        uint v_bits_off = is_res ? v_bits_off_r : v_bits_off_p;
        uint col_scales_off = is_res ? col_scales_off_r : col_scales_off_p;
        uint row_byte = v_bits_off + k_local * v_stride_u32 * 4u;

        for (uint w = 0u; w < v_stride_u32; w += 4u)
        {
            uint v_word = layer_buf.Load(row_byte + (w + (lane_id >> 3u)) * 4u);
            uint bits4 = (v_word >> ((lane_id & 7u) * 4u)) & 0xFu;
            uint j_base = w * 32u + lane_id * 4u;

            if (j_base + 3u < cols)
            {
                float4 x4 = asfloat(x.Load4(j_base * 4u));
                uint2 g2 = layer_buf.Load2(col_scales_off + (j_base >> 1u) * 4u);
                acc += asfloat(asuint(x4.x * f16tof32(g2.x & 0xFFFFu)) ^ (((bits4 & 1u) ^ 1u) << 31));
                acc += asfloat(asuint(x4.y * f16tof32(g2.x >> 16))      ^ (((bits4 & 2u) ^ 2u) << 30));
                acc += asfloat(asuint(x4.z * f16tof32(g2.y & 0xFFFFu)) ^ (((bits4 & 4u) ^ 4u) << 29));
                acc += asfloat(asuint(x4.w * f16tof32(g2.y >> 16))      ^ (((bits4 & 8u) ^ 8u) << 28));
            }
            else if (j_base < cols)
            {
                [unroll]
                for (uint t = 0u; t < 4u; t++)
                {
                    uint j = j_base + t;
                    [branch] if (j < cols)
                    {
                        float x_val = asfloat(x.Load(j * 4u));
                        uint g_pair = layer_buf.Load(col_scales_off + ((j >> 1u) * 4u));
                        float g_val = ((j & 1u) == 0u) ? f16tof32(g_pair & 0xFFFFu) : f16tof32(g_pair >> 16);
                        uint sm1 = (((bits4 >> t) & 1u) ^ 1u) << 31;
                        acc += asfloat(asuint(x_val * g_val) ^ sm1);
                    }
                }
            }
        }
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    [branch] if (k_total < total_rank && lane_id == 0u)
    {
        uint latent_scales_off = is_res ? latent_scales_off_r : latent_scales_off_p;
        uint l_pair = layer_buf.Load(latent_scales_off + ((k_local >> 1u) * 4u));
        float ell_k = ((k_local & 1u) == 0u) ? f16tof32(l_pair & 0xFFFFu) : f16tof32(l_pair >> 16);
        uint z_idx = is_res ? (z_res_float_off + k_local) : k_local;
        z.Store(z_idx * 4u, asuint(s_red[row_in_grp * 32u] * ell_k));
    }
}
";

    /// <summary>
    /// Fused Stage 2 LittleBit-2 GEMV combining Primary + optional Residual + Bias + optional residual stream Y accumulation.
    /// </summary>
    public const string Ltb2Stage2FusedGemv = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint flags;
    uint row_offset;
    uint bias_off;
    uint rank_p;
    uint u_stride_u32_p;
    uint u_bits_off_p;
    uint row_scales_off_p;
    uint rank_r;
    uint u_stride_u32_r;
    uint u_bits_off_r;
    uint row_scales_off_r;
    uint z_res_float_off;
};

ByteAddressBuffer layer_buf : register(t0);
ByteAddressBuffer bias_buf : register(t1);
RWByteAddressBuffer z : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_red[128];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint i = row_offset + gid.x * 4u + row_in_grp;

    float acc_p = 0.0f;
    if (i < rows)
    {
        uint row_byte_p = u_bits_off_p + i * u_stride_u32_p * 4u;
        for (uint w = 0u; w < u_stride_u32_p; w += 4u)
        {
            uint u_word = layer_buf.Load(row_byte_p + (w + (lane_id >> 3u)) * 4u);
            uint bits4 = (u_word >> ((lane_id & 7u) * 4u)) & 0xFu;
            uint k_base = w * 32u + lane_id * 4u;

            if (k_base + 3u < rank_p)
            {
                float4 z4 = asfloat(z.Load4(k_base * 4u));
                acc_p += asfloat(asuint(z4.x) ^ (((bits4 & 1u) ^ 1u) << 31));
                acc_p += asfloat(asuint(z4.y) ^ (((bits4 & 2u) ^ 2u) << 30));
                acc_p += asfloat(asuint(z4.z) ^ (((bits4 & 4u) ^ 4u) << 29));
                acc_p += asfloat(asuint(z4.w) ^ (((bits4 & 8u) ^ 8u) << 28));
            }
            else if (k_base < rank_p)
            {
                [unroll]
                for (uint t = 0u; t < 4u; t++)
                {
                    uint k = k_base + t;
                    if (k < rank_p)
                    {
                        float z_val = asfloat(z.Load(k * 4u));
                        uint sm1 = (((bits4 >> t) & 1u) ^ 1u) << 31;
                        acc_p += asfloat(asuint(z_val) ^ sm1);
                    }
                }
            }
        }
    }

    s_red[s_idx] = acc_p;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    float pri_sum = s_red[row_in_grp * 32u];

    if (rank_r > 0u)
    {
        float acc_r = 0.0f;
        if (i < rows)
        {
            uint row_byte_r = u_bits_off_r + i * u_stride_u32_r * 4u;
            for (uint w = 0u; w < u_stride_u32_r; w += 4u)
            {
                uint u_word = layer_buf.Load(row_byte_r + (w + (lane_id >> 3u)) * 4u);
                uint bits4 = (u_word >> ((lane_id & 7u) * 4u)) & 0xFu;
                uint k_base = w * 32u + lane_id * 4u;

                if (k_base + 3u < rank_r)
                {
                    float4 z4 = asfloat(z.Load4((z_res_float_off + k_base) * 4u));
                    acc_r += asfloat(asuint(z4.x) ^ (((bits4 & 1u) ^ 1u) << 31));
                    acc_r += asfloat(asuint(z4.y) ^ (((bits4 & 2u) ^ 2u) << 30));
                    acc_r += asfloat(asuint(z4.z) ^ (((bits4 & 4u) ^ 4u) << 29));
                    acc_r += asfloat(asuint(z4.w) ^ (((bits4 & 8u) ^ 8u) << 28));
                }
                else if (k_base < rank_r)
                {
                    [unroll]
                    for (uint t = 0u; t < 4u; t++)
                    {
                        uint k = k_base + t;
                        if (k < rank_r)
                        {
                            float z_val = asfloat(z.Load((z_res_float_off + k) * 4u));
                            uint sm1 = (((bits4 >> t) & 1u) ^ 1u) << 31;
                            acc_r += asfloat(asuint(z_val) ^ sm1);
                        }
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
        s_red[s_idx] = acc_r;
        GroupMemoryBarrierWithGroupSync();

        if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
        GroupMemoryBarrierWithGroupSync();
    }

    [branch] if (i < rows && lane_id == 0u)
    {
        uint hp_pair = layer_buf.Load(row_scales_off_p + ((i >> 1u) * 4u));
        float h_p_i = ((i & 1u) == 0u) ? f16tof32(hp_pair & 0xFFFFu) : f16tof32(hp_pair >> 16);
        float val = pri_sum * h_p_i;

        if (rank_r > 0u)
        {
            uint hr_pair = layer_buf.Load(row_scales_off_r + ((i >> 1u) * 4u));
            float h_r_i = ((i & 1u) == 0u) ? f16tof32(hr_pair & 0xFFFFu) : f16tof32(hr_pair >> 16);
            val += s_red[row_in_grp * 32u] * h_r_i;
        }

        [branch] if ((flags & 2u) != 0u)
        {
            val += asfloat(bias_buf.Load(bias_off + i * 4u));
        }
        [branch] if ((flags & 1u) != 0u)
        {
            val += asfloat(y.Load(i * 4u));
        }
        y.Store(i * 4u, asuint(val));
    }
}
";

    public const string EmbedLookupQ8_0AlignedBatch = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint batch_size;
    uint blocks_per_row;
    uint token_offset;
};

ByteAddressBuffer embd : register(t0);
ByteAddressBuffer token_ids : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.y;
    uint col = gid.x * 256u + gtid.x;
    if (t >= batch_size || col >= cols) return;

    uint token_id = token_ids.Load((token_offset + t) * 4u);
    uint b = col >> 5u;
    uint elem = col & 31u;
    uint blk_addr = token_id * (blocks_per_row * 36u) + b * 36u;
    float d = asfloat(embd.Load(blk_addr));
    uint word = embd.Load(blk_addr + 4u + ((elem >> 2u) * 4u));
    uint shift = (elem & 3u) * 8u;
    int q = (int)(((word >> shift) & 0xFFu) ^ 0x80u) - 128;
    dst.Store((t * cols + col) * 4u, asuint(d * (float)q));
}
";

    public const string EmbedLookupQ4_0AlignedBatch = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint batch_size;
    uint blocks_per_row;
    uint token_offset;
};

ByteAddressBuffer embd : register(t0);
ByteAddressBuffer token_ids : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.y;
    uint col = gid.x * 256u + gtid.x;
    if (t >= batch_size || col >= cols) return;

    uint token_id = token_ids.Load((token_offset + t) * 4u);
    uint b = col >> 5u;
    uint elem = col & 31u;
    uint l = elem & 15u;
    uint blk_addr = token_id * (blocks_per_row * 20u) + b * 20u;
    float d = asfloat(embd.Load(blk_addr));
    uint word = embd.Load(blk_addr + 4u + ((l >> 2u) * 4u));
    uint shift = ((l & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
    int q = (int)((word >> shift) & 0xFu) - 8;
    dst.Store((t * cols + col) * 4u, asuint(d * (float)q));
}
";

    /// <summary>
    /// Batched Stage 1 LittleBit-2 GEMM:
    /// <c>Z[t, k] = ell[k] * sum_{j=0..cols-1} sign(V_bit[k, j]) * (g[j] * X[t, j])</c>.
    /// Tile: <c>B_TILE=16</c>, <c>ROW_TILE=32</c>, <c>K_TILE=128</c>.
    /// </summary>
    public const string Ltb2Stage1Gemm = @"
cbuffer Params : register(b0)
{
    uint cols;
    uint rank;
    uint batch_size;
    uint v_stride_u32;
    uint v_bits_off;
    uint col_scales_off;
    uint latent_scales_off;
    uint row_offset;
    uint z_stride_floats;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer z : register(u1);

groupshared float s_X[16][129];
groupshared uint s_W[32][4];

[numthreads(32, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint k = row_offset + gid.y * 32u + tx;
    uint t0 = gid.x * 16u + ty * 2u;
    uint t1 = t0 + 1u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint w = 0u; w < v_stride_u32; w += 4u)
    {
        uint k_base = w * 32u;

        [unroll]
        for (uint s = 0u; s < 4u; s++)
        {
            uint jl = s * 32u + tx;
            uint j = k_base + jl;
            float g_val = 0.0f;
            [branch] if (j < cols)
            {
                uint gp = layer_buf.Load(col_scales_off + ((j >> 1u) * 4u));
                g_val = ((j & 1u) == 0u) ? f16tof32(gp & 0xFFFFu) : f16tof32(gp >> 16);
            }

            uint tl0 = ty;
            uint tok0 = gid.x * 16u + tl0;
            float xv0 = 0.0f;
            [branch] if (tok0 < batch_size && j < cols)
            {
                xv0 = asfloat(x.Load((tok0 * cols + j) * 4u)) * g_val;
            }
            s_X[tl0][jl] = xv0;

            uint tl1 = ty + 8u;
            uint tok1 = gid.x * 16u + tl1;
            float xv1 = 0.0f;
            [branch] if (tok1 < batch_size && j < cols)
            {
                xv1 = asfloat(x.Load((tok1 * cols + j) * 4u)) * g_val;
            }
            s_X[tl1][jl] = xv1;
        }

        [branch] if (k < rank && ty < 4u)
        {
            uint w_idx = w + ty;
            uint w_val = 0u;
            [branch] if (w_idx < v_stride_u32)
            {
                w_val = layer_buf.Load(v_bits_off + (k * v_stride_u32 + w_idx) * 4u);
            }
            s_W[tx][ty] = w_val;
        }

        GroupMemoryBarrierWithGroupSync();

        if (k < rank)
        {
            [unroll]
            for (uint wu = 0u; wu < 4u; wu++)
            {
                uint col_base = k_base + wu * 32u;
                if (col_base < cols)
                {
                    uint wword = s_W[tx][wu];
                    uint limit = min(32u, cols - col_base);
                    for (uint b = 0u; b < limit; b++)
                    {
                        uint jl = wu * 32u + b;
                        uint sm = (((wword >> b) & 1u) ^ 1u) << 31;
                        acc0 += asfloat(asuint(s_X[ty * 2u][jl]) ^ sm);
                        acc1 += asfloat(asuint(s_X[ty * 2u + 1u][jl]) ^ sm);
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    [branch] if (k < rank)
    {
        uint lp = layer_buf.Load(latent_scales_off + ((k >> 1u) * 4u));
        float ell_k = ((k & 1u) == 0u) ? f16tof32(lp & 0xFFFFu) : f16tof32(lp >> 16);
        if (t0 < batch_size) z.Store((t0 * z_stride_floats + k) * 4u, asuint(acc0 * ell_k));
        if (t1 < batch_size) z.Store((t1 * z_stride_floats + k) * 4u, asuint(acc1 * ell_k));
    }
}
";

    /// <summary>
    /// Batched Stage 2 LittleBit-2 GEMM:
    /// <c>Y[t, i] (+)= h[i] * sum_{k=0..rank-1} sign(U_bit[i, k]) * Z[t, k] (+ bias[i])</c>.
    /// </summary>
    public const string Ltb2Stage2Gemm = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint rank;
    uint batch_size;
    uint u_stride_u32;
    uint u_bits_off;
    uint row_scales_off;
    uint flags;
    uint row_offset;
    uint bias_off;
    uint z_stride_floats;
    uint reserved0;
};

ByteAddressBuffer layer_buf : register(t0);
ByteAddressBuffer bias_buf : register(t1);
RWByteAddressBuffer z : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_X[16][129];
groupshared uint s_W[32][4];

[numthreads(32, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint i = row_offset + gid.y * 32u + tx;
    uint t0 = gid.x * 16u + ty * 2u;
    uint t1 = t0 + 1u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint w = 0u; w < u_stride_u32; w += 4u)
    {
        uint k_base = w * 32u;

        [unroll]
        for (uint s = 0u; s < 4u; s++)
        {
            uint jl = s * 32u + tx;
            uint k = k_base + jl;

            uint tl0 = ty;
            uint tok0 = gid.x * 16u + tl0;
            float zv0 = 0.0f;
            [branch] if (tok0 < batch_size && k < rank)
            {
                zv0 = asfloat(z.Load((tok0 * z_stride_floats + k) * 4u));
            }
            s_X[tl0][jl] = zv0;

            uint tl1 = ty + 8u;
            uint tok1 = gid.x * 16u + tl1;
            float zv1 = 0.0f;
            [branch] if (tok1 < batch_size && k < rank)
            {
                zv1 = asfloat(z.Load((tok1 * z_stride_floats + k) * 4u));
            }
            s_X[tl1][jl] = zv1;
        }

        [branch] if (i < rows && ty < 4u)
        {
            uint w_idx = w + ty;
            uint w_val = 0u;
            [branch] if (w_idx < u_stride_u32)
            {
                w_val = layer_buf.Load(u_bits_off + (i * u_stride_u32 + w_idx) * 4u);
            }
            s_W[tx][ty] = w_val;
        }

        GroupMemoryBarrierWithGroupSync();

        if (i < rows)
        {
            [unroll]
            for (uint wu = 0u; wu < 4u; wu++)
            {
                uint rank_base = k_base + wu * 32u;
                if (rank_base < rank)
                {
                    uint wword = s_W[tx][wu];
                    uint limit = min(32u, rank - rank_base);
                    for (uint b = 0u; b < limit; b++)
                    {
                        uint jl = wu * 32u + b;
                        uint sm = (((wword >> b) & 1u) ^ 1u) << 31;
                        acc0 += asfloat(asuint(s_X[ty * 2u][jl]) ^ sm);
                        acc1 += asfloat(asuint(s_X[ty * 2u + 1u][jl]) ^ sm);
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    [branch] if (i < rows)
    {
        uint hp = layer_buf.Load(row_scales_off + ((i >> 1u) * 4u));
        float h_i = ((i & 1u) == 0u) ? f16tof32(hp & 0xFFFFu) : f16tof32(hp >> 16);
        float bias_val = 0.0f;
        [branch] if ((flags & 2u) != 0u)
        {
            bias_val = asfloat(bias_buf.Load(bias_off + i * 4u));
        }

        if (t0 < batch_size)
        {
            float v0 = acc0 * h_i + bias_val;
            [branch] if ((flags & 1u) != 0u) v0 += asfloat(y.Load((t0 * rows + i) * 4u));
            y.Store((t0 * rows + i) * 4u, asuint(v0));
        }
        if (t1 < batch_size)
        {
            float v1 = acc1 * h_i + bias_val;
            [branch] if ((flags & 1u) != 0u) v1 += asfloat(y.Load((t1 * rows + i) * 4u));
            y.Store((t1 * rows + i) * 4u, asuint(v1));
        }
    }
}
";

    /// <summary>
    /// Sparse-column FP16 GEMV for <see cref="Format.GltbTensorKind.LittleBit2Hybrid"/> salient columns.
    /// <c>flags</c>: bit 0 = accumulate into Y.
    /// </summary>
    public const string SalientColF16Gemv = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint salient_count;
    uint sal_row_stride_u32;
    uint col_indices_off;
    uint weights_off;
    uint flags;
    uint row_offset;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_x_tile[256];
groupshared float s_red[128];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint tid_flat = s_idx;
    uint i = row_offset + gid.x * 4u + row_in_grp;

    float acc = 0.0f;
    for (uint s_base = 0u; s_base < salient_count; s_base += 256u)
    {
        uint tile_len = min(256u, salient_count - s_base);

        [unroll]
        for (uint u = 0u; u < 2u; u++)
        {
            uint sl = u * 128u + tid_flat;
            uint s = s_base + sl;
            float xv = 0.0f;
            [branch] if (s < salient_count)
            {
                uint col = layer_buf.Load(col_indices_off + s * 4u);
                xv = asfloat(x.Load(col * 4u));
            }
            s_x_tile[sl] = xv;
        }
        GroupMemoryBarrierWithGroupSync();

        [branch] if (i < rows)
        {
            uint row_byte = weights_off + i * sal_row_stride_u32 * 4u;
            uint s_local = lane_id * 8u;
            [branch] if (s_local + 7u < tile_len)
            {
                uint4 w4 = layer_buf.Load4(row_byte + ((s_base + s_local) >> 1u) * 4u);
                acc += f16tof32(w4.x & 0xFFFFu) * s_x_tile[s_local + 0u];
                acc += f16tof32(w4.x >> 16)      * s_x_tile[s_local + 1u];
                acc += f16tof32(w4.y & 0xFFFFu) * s_x_tile[s_local + 2u];
                acc += f16tof32(w4.y >> 16)      * s_x_tile[s_local + 3u];
                acc += f16tof32(w4.z & 0xFFFFu) * s_x_tile[s_local + 4u];
                acc += f16tof32(w4.z >> 16)      * s_x_tile[s_local + 5u];
                acc += f16tof32(w4.w & 0xFFFFu) * s_x_tile[s_local + 6u];
                acc += f16tof32(w4.w >> 16)      * s_x_tile[s_local + 7u];
            }
            else [branch] if (s_local < tile_len)
            {
                [unroll]
                for (uint t = 0u; t < 8u; t++)
                {
                    uint sl = s_local + t;
                    [branch] if (sl < tile_len)
                    {
                        uint s_abs = s_base + sl;
                        uint w_pair = layer_buf.Load(row_byte + (s_abs >> 1u) * 4u);
                        float wv = ((s_abs & 1u) == 0u) ? f16tof32(w_pair & 0xFFFFu) : f16tof32(w_pair >> 16);
                        acc += wv * s_x_tile[sl];
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    [branch] if (i < rows && lane_id == 0u)
    {
        float val = s_red[row_in_grp * 32u];
        [branch] if ((flags & 1u) != 0u)
        {
            val += asfloat(y.Load(i * 4u));
        }
        y.Store(i * 4u, asuint(val));
    }
}
";

    /// <summary>
    /// Sparse-column Q8_0Aligned GEMV for <see cref="Format.GltbTensorKind.LittleBit2Hybrid"/> salient columns.
    /// <c>flags</c>: bit 0 = accumulate into Y.
    /// </summary>
    public const string SalientColQ8Gemv = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint salient_count;
    uint blocks_per_row;
    uint col_indices_off;
    uint weights_off;
    uint flags;
    uint row_offset;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_x_tile[256];
groupshared float s_red[128];

[numthreads(32, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint lane_id = gtid.x;
    uint row_in_grp = gtid.y;
    uint s_idx = row_in_grp * 32u + lane_id;
    uint tid_flat = s_idx;
    uint i = row_offset + gid.x * 4u + row_in_grp;

    float acc = 0.0f;
    for (uint b_base = 0u; b_base < blocks_per_row; b_base += 8u)
    {
        uint s_base = b_base * 32u;

        [unroll]
        for (uint u = 0u; u < 2u; u++)
        {
            uint sl = u * 128u + tid_flat;
            uint s = s_base + sl;
            float xv = 0.0f;
            [branch] if (s < salient_count)
            {
                uint col = layer_buf.Load(col_indices_off + s * 4u);
                xv = asfloat(x.Load(col * 4u));
            }
            s_x_tile[sl] = xv;
        }
        GroupMemoryBarrierWithGroupSync();

        uint b_local = lane_id >> 2u;
        uint q_grp = lane_id & 3u;
        uint blk = b_base + b_local;

        [branch] if (i < rows && blk < blocks_per_row)
        {
            uint blk_addr = weights_off + (i * blocks_per_row + blk) * 36u;
            float d = asfloat(layer_buf.Load(blk_addr));
            uint w0 = layer_buf.Load(blk_addr + 4u + q_grp * 8u);
            uint w1 = layer_buf.Load(blk_addr + 8u + q_grp * 8u);

            int q0 = (int)((w0 & 0xFFu) ^ 0x80u) - 128;
            int q1 = (int)(((w0 >> 8u) & 0xFFu) ^ 0x80u) - 128;
            int q2 = (int)(((w0 >> 16u) & 0xFFu) ^ 0x80u) - 128;
            int q3 = (int)(((w0 >> 24u) & 0xFFu) ^ 0x80u) - 128;
            int q4 = (int)((w1 & 0xFFu) ^ 0x80u) - 128;
            int q5 = (int)(((w1 >> 8u) & 0xFFu) ^ 0x80u) - 128;
            int q6 = (int)(((w1 >> 16u) & 0xFFu) ^ 0x80u) - 128;
            int q7 = (int)(((w1 >> 24u) & 0xFFu) ^ 0x80u) - 128;

            uint elem_base = b_local * 32u + q_grp * 8u;
            float part = (float)q0 * s_x_tile[elem_base + 0u]
                       + (float)q1 * s_x_tile[elem_base + 1u]
                       + (float)q2 * s_x_tile[elem_base + 2u]
                       + (float)q3 * s_x_tile[elem_base + 3u]
                       + (float)q4 * s_x_tile[elem_base + 4u]
                       + (float)q5 * s_x_tile[elem_base + 5u]
                       + (float)q6 * s_x_tile[elem_base + 6u]
                       + (float)q7 * s_x_tile[elem_base + 7u];
            acc += d * part;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_red[s_idx] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (lane_id < 16u) s_red[s_idx] += s_red[s_idx + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 8u)  s_red[s_idx] += s_red[s_idx + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 4u)  s_red[s_idx] += s_red[s_idx + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 2u)  s_red[s_idx] += s_red[s_idx + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane_id < 1u)  s_red[s_idx] += s_red[s_idx + 1u];
    GroupMemoryBarrierWithGroupSync();

    [branch] if (i < rows && lane_id == 0u)
    {
        float val = s_red[row_in_grp * 32u];
        [branch] if ((flags & 1u) != 0u)
        {
            val += asfloat(y.Load(i * 4u));
        }
        y.Store(i * 4u, asuint(val));
    }
}
";

    /// <summary>
    /// Batched sparse-column FP16 GEMM for <see cref="Format.GltbTensorKind.LittleBit2Hybrid"/> salient columns.
    /// Tile: <c>B_TILE=16</c>, <c>ROW_TILE=32</c>, <c>S_TILE=128</c>.
    /// </summary>
    public const string SalientColF16Gemm = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint salient_count;
    uint batch_size;
    uint sal_row_stride_u32;
    uint col_indices_off;
    uint weights_off;
    uint flags;
    uint row_offset;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_X[16][129];
groupshared uint s_C[128];

[numthreads(32, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint i = row_offset + gid.y * 32u + tx;
    uint t0 = gid.x * 16u + ty * 2u;
    uint t1 = t0 + 1u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint s_base = 0u; s_base < salient_count; s_base += 128u)
    {
        uint tile_len = min(128u, salient_count - s_base);

        if (ty < 4u)
        {
            uint sl = ty * 32u + tx;
            uint s = s_base + sl;
            uint col = 0u;
            [branch] if (s < salient_count)
            {
                col = layer_buf.Load(col_indices_off + s * 4u);
            }
            s_C[sl] = col;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint u = 0u; u < 4u; u++)
        {
            uint sl = u * 32u + tx;
            uint col = s_C[sl];

            uint tok0 = gid.x * 16u + ty;
            float xv0 = 0.0f;
            [branch] if (tok0 < batch_size && sl < tile_len)
            {
                xv0 = asfloat(x.Load((tok0 * cols + col) * 4u));
            }
            s_X[ty][sl] = xv0;

            uint tok1 = tok0 + 8u;
            float xv1 = 0.0f;
            [branch] if (tok1 < batch_size && sl < tile_len)
            {
                xv1 = asfloat(x.Load((tok1 * cols + col) * 4u));
            }
            s_X[ty + 8u][sl] = xv1;
        }
        GroupMemoryBarrierWithGroupSync();

        [branch] if (i < rows)
        {
            uint row_byte = weights_off + i * sal_row_stride_u32 * 4u;
            uint r0 = ty * 2u;
            uint r1 = r0 + 1u;

            for (uint sl = 0u; sl < tile_len; sl += 8u)
            {
                [branch] if (sl + 7u < tile_len)
                {
                    uint4 w4 = layer_buf.Load4(row_byte + ((s_base + sl) >> 1u) * 4u);
                    float w0 = f16tof32(w4.x & 0xFFFFu);
                    float w1 = f16tof32(w4.x >> 16);
                    float w2 = f16tof32(w4.y & 0xFFFFu);
                    float w3 = f16tof32(w4.y >> 16);
                    float w4f = f16tof32(w4.z & 0xFFFFu);
                    float w5 = f16tof32(w4.z >> 16);
                    float w6 = f16tof32(w4.w & 0xFFFFu);
                    float w7 = f16tof32(w4.w >> 16);

                    acc0 += w0 * s_X[r0][sl + 0u] + w1 * s_X[r0][sl + 1u] + w2 * s_X[r0][sl + 2u] + w3 * s_X[r0][sl + 3u]
                          + w4f * s_X[r0][sl + 4u] + w5 * s_X[r0][sl + 5u] + w6 * s_X[r0][sl + 6u] + w7 * s_X[r0][sl + 7u];
                    acc1 += w0 * s_X[r1][sl + 0u] + w1 * s_X[r1][sl + 1u] + w2 * s_X[r1][sl + 2u] + w3 * s_X[r1][sl + 3u]
                          + w4f * s_X[r1][sl + 4u] + w5 * s_X[r1][sl + 5u] + w6 * s_X[r1][sl + 6u] + w7 * s_X[r1][sl + 7u];
                }
                else
                {
                    [unroll]
                    for (uint t = 0u; t < 8u; t++)
                    {
                        uint slt = sl + t;
                        [branch] if (slt < tile_len)
                        {
                            uint s_abs = s_base + slt;
                            uint w_pair = layer_buf.Load(row_byte + (s_abs >> 1u) * 4u);
                            float wv = ((s_abs & 1u) == 0u) ? f16tof32(w_pair & 0xFFFFu) : f16tof32(w_pair >> 16);
                            acc0 += wv * s_X[r0][slt];
                            acc1 += wv * s_X[r1][slt];
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [branch] if (i < rows)
    {
        [branch] if (t0 < batch_size)
        {
            float v0 = acc0;
            [branch] if ((flags & 1u) != 0u) v0 += asfloat(y.Load((t0 * rows + i) * 4u));
            y.Store((t0 * rows + i) * 4u, asuint(v0));
        }
        [branch] if (t1 < batch_size)
        {
            float v1 = acc1;
            [branch] if ((flags & 1u) != 0u) v1 += asfloat(y.Load((t1 * rows + i) * 4u));
            y.Store((t1 * rows + i) * 4u, asuint(v1));
        }
    }
}
";

    /// <summary>
    /// Batched sparse-column Q8_0Aligned GEMM for <see cref="Format.GltbTensorKind.LittleBit2Hybrid"/> salient columns.
    /// Tile: <c>B_TILE=16</c>, <c>ROW_TILE=32</c>, <c>S_TILE=128</c> (4 Q8 blocks).
    /// </summary>
    public const string SalientColQ8Gemm = @"
cbuffer Params : register(b0)
{
    uint rows;
    uint cols;
    uint salient_count;
    uint batch_size;
    uint blocks_per_row;
    uint col_indices_off;
    uint weights_off;
    uint flags;
    uint row_offset;
};

ByteAddressBuffer layer_buf : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer y : register(u1);

groupshared float s_X[16][129];
groupshared uint s_C[128];

[numthreads(32, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint i = row_offset + gid.y * 32u + tx;
    uint t0 = gid.x * 16u + ty * 2u;
    uint t1 = t0 + 1u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b_base = 0u; b_base < blocks_per_row; b_base += 4u)
    {
        uint s_base = b_base * 32u;

        if (ty < 4u)
        {
            uint sl = ty * 32u + tx;
            uint s = s_base + sl;
            uint col = 0u;
            [branch] if (s < salient_count)
            {
                col = layer_buf.Load(col_indices_off + s * 4u);
            }
            s_C[sl] = col;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint u = 0u; u < 4u; u++)
        {
            uint sl = u * 32u + tx;
            uint s = s_base + sl;
            uint col = s_C[sl];

            uint tok0 = gid.x * 16u + ty;
            float xv0 = 0.0f;
            [branch] if (tok0 < batch_size && s < salient_count)
            {
                xv0 = asfloat(x.Load((tok0 * cols + col) * 4u));
            }
            s_X[ty][sl] = xv0;

            uint tok1 = tok0 + 8u;
            float xv1 = 0.0f;
            [branch] if (tok1 < batch_size && s < salient_count)
            {
                xv1 = asfloat(x.Load((tok1 * cols + col) * 4u));
            }
            s_X[ty + 8u][sl] = xv1;
        }
        GroupMemoryBarrierWithGroupSync();

        [branch] if (i < rows)
        {
            uint r0 = ty * 2u;
            uint r1 = r0 + 1u;

            [unroll]
            for (uint bl = 0u; bl < 4u; bl++)
            {
                uint blk = b_base + bl;
                [branch] if (blk < blocks_per_row)
                {
                    uint blk_addr = weights_off + (i * blocks_per_row + blk) * 36u;
                    float d = asfloat(layer_buf.Load(blk_addr));
                    float bacc0 = 0.0f;
                    float bacc1 = 0.0f;

                    [unroll]
                    for (uint w = 0u; w < 8u; w++)
                    {
                        uint qw = layer_buf.Load(blk_addr + 4u + w * 4u);
                        int q0 = (int)((qw & 0xFFu) ^ 0x80u) - 128;
                        int q1 = (int)(((qw >> 8u) & 0xFFu) ^ 0x80u) - 128;
                        int q2 = (int)(((qw >> 16u) & 0xFFu) ^ 0x80u) - 128;
                        int q3 = (int)(((qw >> 24u) & 0xFFu) ^ 0x80u) - 128;
                        uint sl = bl * 32u + w * 4u;

                        bacc0 += (float)q0 * s_X[r0][sl + 0u] + (float)q1 * s_X[r0][sl + 1u] + (float)q2 * s_X[r0][sl + 2u] + (float)q3 * s_X[r0][sl + 3u];
                        bacc1 += (float)q0 * s_X[r1][sl + 0u] + (float)q1 * s_X[r1][sl + 1u] + (float)q2 * s_X[r1][sl + 2u] + (float)q3 * s_X[r1][sl + 3u];
                    }

                    acc0 += d * bacc0;
                    acc1 += d * bacc1;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [branch] if (i < rows)
    {
        [branch] if (t0 < batch_size)
        {
            float v0 = acc0;
            [branch] if ((flags & 1u) != 0u) v0 += asfloat(y.Load((t0 * rows + i) * 4u));
            y.Store((t0 * rows + i) * 4u, asuint(v0));
        }
        [branch] if (t1 < batch_size)
        {
            float v1 = acc1;
            [branch] if ((flags & 1u) != 0u) v1 += asfloat(y.Load((t1 * rows + i) * 4u));
            y.Store((t1 * rows + i) * 4u, asuint(v1));
        }
    }
}
";
}
