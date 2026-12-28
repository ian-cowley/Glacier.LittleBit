namespace Glacier.LittleBit.Gpu;

/// <summary>
/// HLSL <c>cs_5_0</c> compute shaders for dense transformer execution entirely in GPU VRAM:
/// RMSNorm, per-head QK RMSNorm, NeoX &amp; Interleaved RoPE, FP16/Q4_0 KV cache, GQA attention, SwiGLU, VecAdd, and ArgMax.
/// </summary>
public static class TransformerGpuShaders
{
    public const string RmsNorm = @"
cbuffer Params : register(b0)
{
    uint size;
    float eps;
    uint weight_off;
    uint reserved0;
};

ByteAddressBuffer weight : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer dst : register(u1);

groupshared float s_sum[256];

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_GroupThreadID)
{
    float local_sum = 0.0f;
    for (uint i = tid.x; i < size; i += 256u)
    {
        float val = asfloat(x.Load(i * 4u));
        local_sum += val * val;
    }
    s_sum[tid.x] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid.x < s)
        {
            s_sum[tid.x] += s_sum[tid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float rrms = rsqrt((s_sum[0] / (float)size) + eps);
    for (uint j = tid.x; j < size; j += 256u)
    {
        float val = asfloat(x.Load(j * 4u));
        float w = asfloat(weight.Load(weight_off + j * 4u));
        dst.Store(j * 4u, asuint(val * rrms * w));
    }
}
";

    public const string RmsNormHeads = @"
cbuffer Params : register(b0)
{
    uint head_dim;
    uint n_heads;
    float eps;
    uint weight_off;
};

ByteAddressBuffer weight : register(t0);
RWByteAddressBuffer x : register(u0);

groupshared float s_sum[128];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint head_idx = gid.x;
    uint tid = gtid.x;
    if (head_idx >= n_heads) return;

    uint head_offset = head_idx * head_dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < head_dim; i += 128u)
    {
        float v = asfloat(x.Load((head_offset + i) * 4u));
        sum_sq += v * v;
    }
    s_sum[tid] = sum_sq;
    GroupMemoryBarrierWithGroupSync();

    if (tid < 64u) s_sum[tid] += s_sum[tid + 64u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 32u) s_sum[tid] += s_sum[tid + 32u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) s_sum[tid] += s_sum[tid + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 8u)  s_sum[tid] += s_sum[tid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 4u)  s_sum[tid] += s_sum[tid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 2u)  s_sum[tid] += s_sum[tid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 1u)  s_sum[tid] += s_sum[tid + 1u];
    GroupMemoryBarrierWithGroupSync();

    float rrms = rsqrt(s_sum[0] / (float)head_dim + eps);
    for (uint j = tid; j < head_dim; j += 128u)
    {
        float w = asfloat(weight.Load(weight_off + j * 4u));
        uint addr = (head_offset + j) * 4u;
        x.Store(addr, asuint(asfloat(x.Load(addr)) * rrms * w));
    }
}
";

    public const string RoPE = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint pos;
    float freq_base;
    float freq_scale;
    uint rope_layout;
    float yarn_low;
    float yarn_high;
    float yarn_inv_factor;
    float yarn_attn_factor;
};

RWByteAddressBuffer q : register(u0);
RWByteAddressBuffer k : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint half_dim = head_dim >> 1u;
    uint q_half = n_heads_q * half_dim;
    uint total_half = (n_heads_q + n_heads_kv) * half_dim;
    if (id.x >= total_half) return;

    bool is_k = (id.x >= q_half);
    uint local = is_k ? (id.x - q_half) : id.x;
    uint head_idx = local / half_dim;
    uint i = local % half_dim;

    float freq = (1.0f / pow(freq_base, (float)(2u * i) / (float)head_dim)) * freq_scale;
    [branch] if (yarn_inv_factor < 0.999999f)
    {
        float denom = max(yarn_high - yarn_low, 1e-4f);
        float ramp = clamp(((float)i - yarn_low) / denom, 0.0f, 1.0f);
        freq *= (1.0f - ramp) + ramp * yarn_inv_factor;
    }
    float theta = (float)pos * freq;
    float cos_t = cos(theta) * yarn_attn_factor;
    float sin_t = sin(theta) * yarn_attn_factor;

    uint base_idx = head_idx * head_dim;
    uint idx0 = (rope_layout == 0u) ? (base_idx + i) : (base_idx + 2u * i);
    uint idx1 = (rope_layout == 0u) ? (base_idx + i + half_dim) : (base_idx + 2u * i + 1u);

    if (is_k)
    {
        float v0 = asfloat(k.Load(idx0 * 4u));
        float v1 = asfloat(k.Load(idx1 * 4u));
        k.Store(idx0 * 4u, asuint(v0 * cos_t - v1 * sin_t));
        k.Store(idx1 * 4u, asuint(v0 * sin_t + v1 * cos_t));
    }
    else
    {
        float v0 = asfloat(q.Load(idx0 * 4u));
        float v1 = asfloat(q.Load(idx1 * 4u));
        q.Store(idx0 * 4u, asuint(v0 * cos_t - v1 * sin_t));
        q.Store(idx1 * 4u, asuint(v0 * sin_t + v1 * cos_t));
    }
}
";

    public const string KvCacheStoreF16 = @"
cbuffer Params : register(b0)
{
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint pos;
};

RWByteAddressBuffer k : register(u0);
RWByteAddressBuffer v : register(u1);
RWStructuredBuffer<uint> k_cache : register(u2);
RWStructuredBuffer<uint> v_cache : register(u3);

[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (pos >= max_seq_len) return;
    uint pairs = (head_dim + 1u) >> 1u;
    uint total = n_heads_kv * pairs;
    if (id.x >= total) return;

    uint h = id.x / pairs;
    uint d_pair = id.x % pairs;
    uint in0 = h * head_dim + d_pair * 2u;
    bool has1 = (d_pair * 2u + 1u) < head_dim;

    float k0 = asfloat(k.Load(in0 * 4u));
    float k1 = 0.0f;
    float v0 = asfloat(v.Load(in0 * 4u));
    float v1 = 0.0f;
    [branch] if (has1)
    {
        k1 = asfloat(k.Load((in0 + 1u) * 4u));
        v1 = asfloat(v.Load((in0 + 1u) * 4u));
    }

    uint cache_idx = (h * max_seq_len + pos) * pairs + d_pair;
    k_cache[cache_idx] = f32tof16(k0) | (has1 ? (f32tof16(k1) << 16) : 0u);
    v_cache[cache_idx] = f32tof16(v0) | (has1 ? (f32tof16(v1) << 16) : 0u);
}
";

    public const string KvCacheStoreQ4_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint pos;
};

RWByteAddressBuffer k : register(u0);
RWByteAddressBuffer v : register(u1);
RWStructuredBuffer<uint> k_cache : register(u2);
RWStructuredBuffer<uint> v_cache : register(u3);

groupshared float s_kmax[64];
groupshared float s_vmax[64];
groupshared uint s_kq[64];
groupshared uint s_vq[64];
groupshared uint s_sk[2];
groupshared uint s_sv[2];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    if (pos >= max_seq_len) return;

    uint nb = (head_dim + 31u) >> 5;
    uint num_pairs = (nb + 1u) >> 1;
    uint h = gid.x / num_pairs;
    uint pair_idx = gid.x % num_pairs;
    if (h >= n_heads_kv) return;

    uint tid = gtid.x;
    uint sub = tid >> 5;
    uint lane = tid & 31u;
    uint blk = pair_idx * 2u + sub;
    bool valid_blk = (blk < nb);
    uint d = blk * 32u + lane;

    float kv = 0.0f;
    float vv = 0.0f;
    [branch] if (valid_blk && d < head_dim)
    {
        kv = asfloat(k.Load((h * head_dim + d) * 4u));
        vv = asfloat(v.Load((h * head_dim + d) * 4u));
    }

    s_kmax[tid] = isfinite(kv) ? abs(kv) : (isinf(kv) ? 458528.0f : 0.0f);
    s_vmax[tid] = isfinite(vv) ? abs(vv) : (isinf(vv) ? 458528.0f : 0.0f);
    GroupMemoryBarrierWithGroupSync();

    if (lane < 16u) { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 16u]); s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 16u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 8u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 8u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 4u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 4u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 2u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 2u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 2u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 1u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 1u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 1u]); }
    GroupMemoryBarrierWithGroupSync();

    float amax_k = min(s_kmax[sub * 32u], 458528.0f);
    float amax_v = min(s_vmax[sub * 32u], 458528.0f);

    float dk_raw = clamp(amax_k / 7.0f, 0.0f, 65504.0f);
    float dv_raw = clamp(amax_v / 7.0f, 0.0f, 65504.0f);
    if (!isfinite(dk_raw)) dk_raw = 65504.0f;
    if (!isfinite(dv_raw)) dv_raw = 65504.0f;
    uint hk = f32tof16(dk_raw);
    uint hv = f32tof16(dv_raw);
    float dk = f16tof32(hk);
    float dv = f16tof32(hv);

    float inv_dk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
    float inv_dv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;

    int qk = isnan(kv) ? 8 : (isinf(kv) ? (kv > 0.0f ? 15 : 0) : ((dk > 0.0f) ? clamp((int)round(kv * inv_dk) + 8, 0, 15) : 8));
    int qv = isnan(vv) ? 8 : (isinf(vv) ? (vv > 0.0f ? 15 : 0) : ((dv > 0.0f) ? clamp((int)round(vv * inv_dv) + 8, 0, 15) : 8));

    s_kq[tid] = (uint)qk;
    s_vq[tid] = (uint)qv;
    if (lane == 0u)
    {
        s_sk[sub] = valid_blk ? (hk & 0xFFFFu) : 0u;
        s_sv[sub] = valid_blk ? (hv & 0xFFFFu) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint row_uints = nb * 4u + num_pairs;
    uint row_base = (h * max_seq_len + pos) * row_uints;

    if (valid_blk && lane < 4u)
    {
        uint b_base = sub * 32u + lane * 4u;
        uint kb0 = s_kq[b_base + 0u] | (s_kq[b_base + 16u] << 4);
        uint kb1 = s_kq[b_base + 1u] | (s_kq[b_base + 17u] << 4);
        uint kb2 = s_kq[b_base + 2u] | (s_kq[b_base + 18u] << 4);
        uint kb3 = s_kq[b_base + 3u] | (s_kq[b_base + 19u] << 4);
        k_cache[row_base + blk * 4u + lane] = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);

        uint vb0 = s_vq[b_base + 0u] | (s_vq[b_base + 16u] << 4);
        uint vb1 = s_vq[b_base + 1u] | (s_vq[b_base + 17u] << 4);
        uint vb2 = s_vq[b_base + 2u] | (s_vq[b_base + 18u] << 4);
        uint vb3 = s_vq[b_base + 3u] | (s_vq[b_base + 19u] << 4);
        v_cache[row_base + blk * 4u + lane] = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
    }

    if (tid == 0u)
    {
        k_cache[row_base + nb * 4u + pair_idx] = (s_sk[0] & 0xFFFFu) | ((s_sk[1] & 0xFFFFu) << 16);
        v_cache[row_base + nb * 4u + pair_idx] = (s_sv[0] & 0xFFFFu) | ((s_sv[1] & 0xFFFFu) << 16);
    }
}
";

    public const string AttentionGqaF16 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint pos;
    float attn_scale;
};

RWByteAddressBuffer q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWByteAddressBuffer attn_out : register(u3);

groupshared float s_red[128];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q || pos >= max_seq_len) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint q_base = h * head_dim;
    uint half_dim = (head_dim + 1u) >> 1;

    float q_reg[4];
    float acc[4];
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        float qv = 0.0f;
        [branch] if (d < head_dim)
        {
            qv = asfloat(q.Load((q_base + d) * 4u));
        }
        q_reg[c] = qv;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (uint t = 0u; t <= pos; t++)
    {
        uint kv_base = (h_kv * max_seq_len + t) * half_dim;
        float dot_part = 0.0f;
        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint k_packed = k_cache[kv_base + (d >> 1u)];
                float k_d = ((d & 1u) == 0u) ? f16tof32(k_packed & 0xFFFFu) : f16tof32(k_packed >> 16);
                dot_part += q_reg[c] * k_d;
            }
        }

        s_red[tid] = dot_part;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;
        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint v_packed = v_cache[kv_base + (d >> 1u)];
                float v_d = ((d & 1u) == 0u) ? f16tof32(v_packed & 0xFFFFu) : f16tof32(v_packed >> 16);
                acc[c] = acc[c] * alpha + w_t * v_d;
            }
        }
        l = l * alpha + w_t;
        m = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        if (d < head_dim)
        {
            attn_out.Store((q_base + d) * 4u, asuint(acc[c] * inv_l));
        }
    }
}
";

    public const string AttentionGqaQ4_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint pos;
    float attn_scale;
};

RWByteAddressBuffer q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWByteAddressBuffer attn_out : register(u3);

groupshared float s_red[128];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q || pos >= max_seq_len) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint q_base = h * head_dim;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 4u + ((nb + 1u) >> 1);

    float q_reg[4];
    float acc[4];
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        float qv = 0.0f;
        [branch] if (d < head_dim)
        {
            qv = asfloat(q.Load((q_base + d) * 4u));
        }
        q_reg[c] = qv;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (uint t = 0u; t <= pos; t++)
    {
        uint row_base = (h_kv * max_seq_len + t) * row_uints;
        float dot_part = 0.0f;
        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint blk = d >> 5;
                uint elem = d & 31u;
                uint l_idx = elem & 15u;
                uint k_word = k_cache[row_base + blk * 4u + (l_idx >> 2)];
                uint k_sword = k_cache[row_base + nb * 4u + (blk >> 1)];
                float k_scale = ((blk & 1u) == 0u) ? f16tof32(k_sword & 0xFFFFu) : f16tof32(k_sword >> 16);
                uint k_shift = ((l_idx & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
                int k_nib = (int)((k_word >> k_shift) & 0xFu) - 8;
                dot_part += q_reg[c] * (k_scale * (float)k_nib);
            }
        }

        s_red[tid] = dot_part;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;
        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint blk = d >> 5;
                uint elem = d & 31u;
                uint l_idx = elem & 15u;
                uint v_word = v_cache[row_base + blk * 4u + (l_idx >> 2)];
                uint v_sword = v_cache[row_base + nb * 4u + (blk >> 1)];
                float v_scale = ((blk & 1u) == 0u) ? f16tof32(v_sword & 0xFFFFu) : f16tof32(v_sword >> 16);
                uint v_shift = ((l_idx & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
                int v_nib = (int)((v_word >> v_shift) & 0xFu) - 8;
                acc[c] = acc[c] * alpha + w_t * (v_scale * (float)v_nib);
            }
        }
        l = l * alpha + w_t;
        m = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        if (d < head_dim)
        {
            attn_out.Store((q_base + d) * 4u, asuint(acc[c] * inv_l));
        }
    }
}
";

    public const string SwiGLU = @"
cbuffer Params : register(b0)
{
    uint size;
};

RWByteAddressBuffer gate : register(u0);
RWByteAddressBuffer up : register(u1);
RWByteAddressBuffer dst : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    if (idx < size)
    {
        float g = asfloat(gate.Load(idx * 4u));
        float u = asfloat(up.Load(idx * 4u));
        float silu = g / (1.0f + exp(-g));
        dst.Store(idx * 4u, asuint(silu * u));
    }
}
";

    public const string VecAdd = @"
cbuffer Params : register(b0)
{
    uint size;
};

RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    if (idx < size)
    {
        float a = asfloat(dst.Load(idx * 4u));
        float b = asfloat(src.Load(idx * 4u));
        dst.Store(idx * 4u, asuint(a + b));
    }
}
";

    public const string ArgMax = @"
cbuffer Params : register(b0)
{
    uint size;
};

RWByteAddressBuffer logits : register(u0);
RWByteAddressBuffer best_token : register(u1);

groupshared float s_val[256];
groupshared int s_idx[256];

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_GroupThreadID)
{
    float max_val = 0.0f;
    int max_idx = -1;

    for (uint i = tid.x; i < size; i += 256u)
    {
        uint bits = logits.Load(i * 4u);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
            continue;

        float val = asfloat(bits);
        if (max_idx < 0 || val > max_val || (val == max_val && (int)i < max_idx))
        {
            max_val = val;
            max_idx = (int)i;
        }
    }

    s_val[tid.x] = max_val;
    s_idx[tid.x] = max_idx;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid.x < s)
        {
            int r_idx = s_idx[tid.x + s];
            if (r_idx >= 0)
            {
                int l_idx = s_idx[tid.x];
                float r_val = s_val[tid.x + s];
                float l_val = s_val[tid.x];
                if (l_idx < 0 || r_val > l_val || (r_val == l_val && r_idx < l_idx))
                {
                    s_val[tid.x] = r_val;
                    s_idx[tid.x] = r_idx;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid.x == 0u)
    {
        best_token.Store(0u, (uint)s_idx[0]);
    }
}
";

    /// <summary>
    /// Fused per-head QK RMSNorm (optional) + NeoX/Interleaved RoPE across Q and K heads (<c>head_dim &lt;= 512</c>).
    /// </summary>
    public const string RmsNormHeadsRoPE = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint pos;
    float freq_base;
    float freq_scale;
    uint rope_layout;
    float eps;
    uint q_norm_off;
    uint k_norm_off;
    uint flags;
    float yarn_low;
    float yarn_high;
    float yarn_inv_factor;
    float yarn_attn_factor;
};

ByteAddressBuffer norm_weights : register(t0);
RWByteAddressBuffer q : register(u0);
RWByteAddressBuffer k : register(u1);

groupshared float s_sum[128];
groupshared float s_head[512];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint total_heads = n_heads_q + n_heads_kv;
    if (gid.x >= total_heads || head_dim > 512u || head_dim == 0u) return;

    uint tid = gtid.x;
    bool is_k = (gid.x >= n_heads_q);
    uint h = is_k ? (gid.x - n_heads_q) : gid.x;
    uint head_base = h * head_dim;
    bool apply_norm = is_k ? ((flags & 2u) != 0u) : ((flags & 1u) != 0u);
    uint w_off = is_k ? k_norm_off : q_norm_off;

    float sum_sq = 0.0f;
    for (uint i = tid; i < head_dim; i += 128u)
    {
        float v;
        [branch] if (is_k)
        {
            v = asfloat(k.Load((head_base + i) * 4u));
        }
        else
        {
            v = asfloat(q.Load((head_base + i) * 4u));
        }
        s_head[i] = v;
        sum_sq += v * v;
    }

    if (apply_norm)
    {
        s_sum[tid] = sum_sq;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 64u) s_sum[tid] += s_sum[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_sum[tid] += s_sum[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_sum[tid] += s_sum[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_sum[tid] += s_sum[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_sum[tid] += s_sum[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_sum[tid] += s_sum[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_sum[tid] += s_sum[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float rrms = rsqrt(s_sum[0] / (float)head_dim + eps);
        for (uint j = tid; j < head_dim; j += 128u)
        {
            float w = asfloat(norm_weights.Load(w_off + j * 4u));
            s_head[j] = s_head[j] * rrms * w;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint half_dim = head_dim >> 1u;
    for (uint p = tid; p < half_dim; p += 128u)
    {
        uint idx0 = (rope_layout == 0u) ? p : (2u * p);
        uint idx1 = (rope_layout == 0u) ? (p + half_dim) : (2u * p + 1u);
        float v0 = s_head[idx0];
        float v1 = s_head[idx1];

        float freq = (1.0f / pow(freq_base, (float)(2u * p) / (float)head_dim)) * freq_scale;
        [branch] if (yarn_inv_factor < 0.999999f)
        {
            float denom = max(yarn_high - yarn_low, 1e-4f);
            float ramp = clamp(((float)p - yarn_low) / denom, 0.0f, 1.0f);
            freq *= (1.0f - ramp) + ramp * yarn_inv_factor;
        }
        float theta = (float)pos * freq;
        float cos_t = cos(theta) * yarn_attn_factor;
        float sin_t = sin(theta) * yarn_attn_factor;

        float out0 = v0 * cos_t - v1 * sin_t;
        float out1 = v0 * sin_t + v1 * cos_t;

        if (is_k)
        {
            k.Store((head_base + idx0) * 4u, asuint(out0));
            k.Store((head_base + idx1) * 4u, asuint(out1));
        }
        else
        {
            q.Store((head_base + idx0) * 4u, asuint(out0));
            q.Store((head_base + idx1) * 4u, asuint(out1));
        }
    }
}
";

    public const string RmsNormBatch = @"
cbuffer Params : register(b0)
{
    uint size;
    uint batch_size;
    float eps;
    uint weight_off;
    uint src_byte_off;
    uint dst_byte_off;
};

ByteAddressBuffer weight : register(t0);
RWByteAddressBuffer x : register(u0);
RWByteAddressBuffer dst : register(u1);

groupshared float s_sum[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.x;
    if (t >= batch_size) return;

    uint tid = gtid.x;
    uint src_base = src_byte_off + t * size * 4u;
    uint dst_base = dst_byte_off + t * size * 4u;

    float local_sum = 0.0f;
    for (uint i = tid; i < size; i += 256u)
    {
        float val = asfloat(x.Load(src_base + i * 4u));
        local_sum += val * val;
    }
    s_sum[tid] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_sum[tid] += s_sum[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float rrms = rsqrt((s_sum[0] / (float)size) + eps);
    for (uint j = tid; j < size; j += 256u)
    {
        float val = asfloat(x.Load(src_base + j * 4u));
        float w = asfloat(weight.Load(weight_off + j * 4u));
        dst.Store(dst_base + j * 4u, asuint(val * rrms * w));
    }
}
";

    public const string RmsNormHeadsBatch = @"
cbuffer Params : register(b0)
{
    uint head_dim;
    uint n_heads;
    uint batch_size;
    float eps;
    uint weight_off;
};

ByteAddressBuffer weight : register(t0);
RWByteAddressBuffer x : register(u0);

groupshared float s_sum[128];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint head_idx = gid.x;
    uint t = gid.y;
    uint tid = gtid.x;
    if (head_idx >= n_heads || t >= batch_size) return;

    uint head_offset = (t * n_heads + head_idx) * head_dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < head_dim; i += 128u)
    {
        float v = asfloat(x.Load((head_offset + i) * 4u));
        sum_sq += v * v;
    }
    s_sum[tid] = sum_sq;
    GroupMemoryBarrierWithGroupSync();

    if (tid < 64u) s_sum[tid] += s_sum[tid + 64u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 32u) s_sum[tid] += s_sum[tid + 32u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) s_sum[tid] += s_sum[tid + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 8u)  s_sum[tid] += s_sum[tid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 4u)  s_sum[tid] += s_sum[tid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 2u)  s_sum[tid] += s_sum[tid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (tid < 1u)  s_sum[tid] += s_sum[tid + 1u];
    GroupMemoryBarrierWithGroupSync();

    float rrms = rsqrt(s_sum[0] / (float)head_dim + eps);
    for (uint j = tid; j < head_dim; j += 128u)
    {
        float w = asfloat(weight.Load(weight_off + j * 4u));
        uint addr = (head_offset + j) * 4u;
        x.Store(addr, asuint(asfloat(x.Load(addr)) * rrms * w));
    }
}
";

    public const string RoPEBatch = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint start_pos;
    uint batch_size;
    float freq_base;
    float freq_scale;
    uint rope_layout;
    float yarn_low;
    float yarn_high;
    float yarn_inv_factor;
    float yarn_attn_factor;
};

RWByteAddressBuffer q : register(u0);
RWByteAddressBuffer k : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.y;
    if (t >= batch_size) return;

    uint elem_x = gid.x * 256u + gtid.x;
    uint half_dim = head_dim >> 1u;
    uint q_half = n_heads_q * half_dim;
    uint total_half = (n_heads_q + n_heads_kv) * half_dim;
    if (elem_x >= total_half) return;

    bool is_k = (elem_x >= q_half);
    uint local = is_k ? (elem_x - q_half) : elem_x;
    uint head_idx = local / half_dim;
    uint i = local % half_dim;
    uint pos = start_pos + t;

    float freq = (1.0f / pow(freq_base, (float)(2u * i) / (float)head_dim)) * freq_scale;
    [branch] if (yarn_inv_factor < 0.999999f)
    {
        float denom = max(yarn_high - yarn_low, 1e-4f);
        float ramp = clamp(((float)i - yarn_low) / denom, 0.0f, 1.0f);
        freq *= (1.0f - ramp) + ramp * yarn_inv_factor;
    }
    float theta = (float)pos * freq;
    float cos_t = cos(theta) * yarn_attn_factor;
    float sin_t = sin(theta) * yarn_attn_factor;

    uint base_idx = is_k
        ? ((t * n_heads_kv + head_idx) * head_dim)
        : ((t * n_heads_q + head_idx) * head_dim);
    uint idx0 = (rope_layout == 0u) ? (base_idx + i) : (base_idx + 2u * i);
    uint idx1 = (rope_layout == 0u) ? (base_idx + i + half_dim) : (base_idx + 2u * i + 1u);

    if (is_k)
    {
        float v0 = asfloat(k.Load(idx0 * 4u));
        float v1 = asfloat(k.Load(idx1 * 4u));
        k.Store(idx0 * 4u, asuint(v0 * cos_t - v1 * sin_t));
        k.Store(idx1 * 4u, asuint(v0 * sin_t + v1 * cos_t));
    }
    else
    {
        float v0 = asfloat(q.Load(idx0 * 4u));
        float v1 = asfloat(q.Load(idx1 * 4u));
        q.Store(idx0 * 4u, asuint(v0 * cos_t - v1 * sin_t));
        q.Store(idx1 * 4u, asuint(v0 * sin_t + v1 * cos_t));
    }
}
";

    public const string KvCacheStoreF16Batch = @"
cbuffer Params : register(b0)
{
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint start_pos;
    uint batch_size;
};

RWByteAddressBuffer k : register(u0);
RWByteAddressBuffer v : register(u1);
RWStructuredBuffer<uint> k_cache : register(u2);
RWStructuredBuffer<uint> v_cache : register(u3);

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.y;
    if (t >= batch_size) return;
    uint pos = start_pos + t;
    if (pos >= max_seq_len) return;

    uint elem_x = gid.x * 128u + gtid.x;
    uint pairs = (head_dim + 1u) >> 1u;
    uint total = n_heads_kv * pairs;
    if (elem_x >= total) return;

    uint h = elem_x / pairs;
    uint d_pair = elem_x % pairs;
    uint in0 = (t * n_heads_kv + h) * head_dim + d_pair * 2u;
    bool has1 = (d_pair * 2u + 1u) < head_dim;

    float k0 = asfloat(k.Load(in0 * 4u));
    float k1 = 0.0f;
    float v0 = asfloat(v.Load(in0 * 4u));
    float v1 = 0.0f;
    [branch] if (has1)
    {
        k1 = asfloat(k.Load((in0 + 1u) * 4u));
        v1 = asfloat(v.Load((in0 + 1u) * 4u));
    }

    uint cache_idx = (h * max_seq_len + pos) * pairs + d_pair;
    k_cache[cache_idx] = f32tof16(k0) | (has1 ? (f32tof16(k1) << 16) : 0u);
    v_cache[cache_idx] = f32tof16(v0) | (has1 ? (f32tof16(v1) << 16) : 0u);
}
";

    public const string KvCacheStoreQ4_0Batch = @"
cbuffer Params : register(b0)
{
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint start_pos;
    uint batch_size;
};

RWByteAddressBuffer k : register(u0);
RWByteAddressBuffer v : register(u1);
RWStructuredBuffer<uint> k_cache : register(u2);
RWStructuredBuffer<uint> v_cache : register(u3);

groupshared float s_kmax[64];
groupshared float s_vmax[64];
groupshared uint s_kq[64];
groupshared uint s_vq[64];
groupshared uint s_sk[2];
groupshared uint s_sv[2];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint t = gid.y;
    if (t >= batch_size) return;
    uint pos = start_pos + t;
    if (pos >= max_seq_len) return;

    uint nb = (head_dim + 31u) >> 5;
    uint num_pairs = (nb + 1u) >> 1;
    uint h = gid.x / num_pairs;
    uint pair_idx = gid.x % num_pairs;
    if (h >= n_heads_kv) return;

    uint tid = gtid.x;
    uint sub = tid >> 5;
    uint lane = tid & 31u;
    uint blk = pair_idx * 2u + sub;
    bool valid_blk = (blk < nb);
    uint d = blk * 32u + lane;
    uint in_base = (t * n_heads_kv + h) * head_dim;

    float kv = 0.0f;
    float vv = 0.0f;
    [branch] if (valid_blk && d < head_dim)
    {
        kv = asfloat(k.Load((in_base + d) * 4u));
        vv = asfloat(v.Load((in_base + d) * 4u));
    }

    s_kmax[tid] = isfinite(kv) ? abs(kv) : (isinf(kv) ? 458528.0f : 0.0f);
    s_vmax[tid] = isfinite(vv) ? abs(vv) : (isinf(vv) ? 458528.0f : 0.0f);
    GroupMemoryBarrierWithGroupSync();

    if (lane < 16u) { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 16u]); s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 16u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 8u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 8u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 4u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 4u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 2u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 2u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 2u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 1u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 1u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 1u]); }
    GroupMemoryBarrierWithGroupSync();

    float amax_k = min(s_kmax[sub * 32u], 458528.0f);
    float amax_v = min(s_vmax[sub * 32u], 458528.0f);

    float dk_raw = clamp(amax_k / 7.0f, 0.0f, 65504.0f);
    float dv_raw = clamp(amax_v / 7.0f, 0.0f, 65504.0f);
    if (!isfinite(dk_raw)) dk_raw = 65504.0f;
    if (!isfinite(dv_raw)) dv_raw = 65504.0f;
    uint hk = f32tof16(dk_raw);
    uint hv = f32tof16(dv_raw);
    float dk = f16tof32(hk);
    float dv = f16tof32(hv);

    float inv_dk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
    float inv_dv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;

    int qk = isnan(kv) ? 8 : (isinf(kv) ? (kv > 0.0f ? 15 : 0) : ((dk > 0.0f) ? clamp((int)round(kv * inv_dk) + 8, 0, 15) : 8));
    int qv = isnan(vv) ? 8 : (isinf(vv) ? (vv > 0.0f ? 15 : 0) : ((dv > 0.0f) ? clamp((int)round(vv * inv_dv) + 8, 0, 15) : 8));

    s_kq[tid] = (uint)qk;
    s_vq[tid] = (uint)qv;
    if (lane == 0u)
    {
        s_sk[sub] = valid_blk ? (hk & 0xFFFFu) : 0u;
        s_sv[sub] = valid_blk ? (hv & 0xFFFFu) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint row_uints = nb * 4u + num_pairs;
    uint row_base = (h * max_seq_len + pos) * row_uints;

    if (valid_blk && lane < 4u)
    {
        uint b_base = sub * 32u + lane * 4u;
        uint kb0 = s_kq[b_base + 0u] | (s_kq[b_base + 16u] << 4);
        uint kb1 = s_kq[b_base + 1u] | (s_kq[b_base + 17u] << 4);
        uint kb2 = s_kq[b_base + 2u] | (s_kq[b_base + 18u] << 4);
        uint kb3 = s_kq[b_base + 3u] | (s_kq[b_base + 19u] << 4);
        k_cache[row_base + blk * 4u + lane] = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);

        uint vb0 = s_vq[b_base + 0u] | (s_vq[b_base + 16u] << 4);
        uint vb1 = s_vq[b_base + 1u] | (s_vq[b_base + 17u] << 4);
        uint vb2 = s_vq[b_base + 2u] | (s_vq[b_base + 18u] << 4);
        uint vb3 = s_vq[b_base + 3u] | (s_vq[b_base + 19u] << 4);
        v_cache[row_base + blk * 4u + lane] = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
    }

    if (tid == 0u)
    {
        k_cache[row_base + nb * 4u + pair_idx] = (s_sk[0] & 0xFFFFu) | ((s_sk[1] & 0xFFFFu) << 16);
        v_cache[row_base + nb * 4u + pair_idx] = (s_sv[0] & 0xFFFFu) | ((s_sv[1] & 0xFFFFu) << 16);
    }
}
";

    public const string AttentionGqaF16Batch = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint start_pos;
    uint batch_size;
    float attn_scale;
};

RWByteAddressBuffer q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWByteAddressBuffer attn_out : register(u3);

groupshared float s_red[128];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    uint t_q = gid.y;
    uint q_pos = start_pos + t_q;
    if (h >= n_heads_q || t_q >= batch_size || q_pos >= max_seq_len) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint q_base = (t_q * n_heads_q + h) * head_dim;
    uint half_dim = (head_dim + 1u) >> 1;

    float q_reg[4];
    float acc[4];
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        float qv = 0.0f;
        [branch] if (d < head_dim)
        {
            qv = asfloat(q.Load((q_base + d) * 4u));
        }
        q_reg[c] = qv;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (uint t = 0u; t <= q_pos; t++)
    {
        uint kv_base = (h_kv * max_seq_len + t) * half_dim;
        float dot_part = 0.0f;
        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint k_packed = k_cache[kv_base + (d >> 1u)];
                float k_d = ((d & 1u) == 0u) ? f16tof32(k_packed & 0xFFFFu) : f16tof32(k_packed >> 16);
                dot_part += q_reg[c] * k_d;
            }
        }

        s_red[tid] = dot_part;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;
        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint v_packed = v_cache[kv_base + (d >> 1u)];
                float v_d = ((d & 1u) == 0u) ? f16tof32(v_packed & 0xFFFFu) : f16tof32(v_packed >> 16);
                acc[c] = acc[c] * alpha + w_t * v_d;
            }
        }
        l = l * alpha + w_t;
        m = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        if (d < head_dim)
        {
            attn_out.Store((q_base + d) * 4u, asuint(acc[c] * inv_l));
        }
    }
}
";

    public const string AttentionGqaQ4_0Batch = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint start_pos;
    uint batch_size;
    float attn_scale;
};

RWByteAddressBuffer q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWByteAddressBuffer attn_out : register(u3);

groupshared float s_red[128];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    uint t_q = gid.y;
    uint q_pos = start_pos + t_q;
    if (h >= n_heads_q || t_q >= batch_size || q_pos >= max_seq_len) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint q_base = (t_q * n_heads_q + h) * head_dim;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 4u + ((nb + 1u) >> 1);

    float q_reg[4];
    float acc[4];
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        float qv = 0.0f;
        [branch] if (d < head_dim)
        {
            qv = asfloat(q.Load((q_base + d) * 4u));
        }
        q_reg[c] = qv;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (uint t = 0u; t <= q_pos; t++)
    {
        uint row_base = (h_kv * max_seq_len + t) * row_uints;
        float dot_part = 0.0f;
        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint blk = d >> 5;
                uint elem = d & 31u;
                uint l_idx = elem & 15u;
                uint k_word = k_cache[row_base + blk * 4u + (l_idx >> 2)];
                uint k_sword = k_cache[row_base + nb * 4u + (blk >> 1)];
                float k_scale = ((blk & 1u) == 0u) ? f16tof32(k_sword & 0xFFFFu) : f16tof32(k_sword >> 16);
                uint k_shift = ((l_idx & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
                int k_nib = (int)((k_word >> k_shift) & 0xFu) - 8;
                dot_part += q_reg[c] * (k_scale * (float)k_nib);
            }
        }

        s_red[tid] = dot_part;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;
        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            uint d = tid + c * 128u;
            [branch] if (d < head_dim)
            {
                uint blk = d >> 5;
                uint elem = d & 31u;
                uint l_idx = elem & 15u;
                uint v_word = v_cache[row_base + blk * 4u + (l_idx >> 2)];
                uint v_sword = v_cache[row_base + nb * 4u + (blk >> 1)];
                float v_scale = ((blk & 1u) == 0u) ? f16tof32(v_sword & 0xFFFFu) : f16tof32(v_sword >> 16);
                uint v_shift = ((l_idx & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
                int v_nib = (int)((v_word >> v_shift) & 0xFu) - 8;
                acc[c] = acc[c] * alpha + w_t * (v_scale * (float)v_nib);
            }
        }
        l = l * alpha + w_t;
        m = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint d = tid + c * 128u;
        if (d < head_dim)
        {
            attn_out.Store((q_base + d) * 4u, asuint(acc[c] * inv_l));
        }
    }
}
";

    public const string SwiGLUBatch = @"
cbuffer Params : register(b0)
{
    uint size;
    uint batch_size;
};

RWByteAddressBuffer gate : register(u0);
RWByteAddressBuffer up : register(u1);
RWByteAddressBuffer dst : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint c = gid.x * 256u + gtid.x;
    uint t = gid.y;
    if (c < size && t < batch_size)
    {
        uint idx = t * size + c;
        float g = asfloat(gate.Load(idx * 4u));
        float u = asfloat(up.Load(idx * 4u));
        float silu = g / (1.0f + exp(-g));
        dst.Store(idx * 4u, asuint(silu * u));
    }
}
";

    public const string VecAddBatch = @"
cbuffer Params : register(b0)
{
    uint size;
    uint batch_size;
};

RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint c = gid.x * 256u + gtid.x;
    uint t = gid.y;
    if (c < size && t < batch_size)
    {
        uint idx = t * size + c;
        float a = asfloat(dst.Load(idx * 4u));
        float b = asfloat(src.Load(idx * 4u));
        dst.Store(idx * 4u, asuint(a + b));
    }
}
";
}
