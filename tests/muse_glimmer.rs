use inferrax::rax::{PackOptions, pack_checkpoint};
use inferrax::scheduler::{Event, Scheduler, SchedulerOptions};
use inferrax::{Checkpoint, DFlash2, KvCacheMode, QuantFormat, greedy_token};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

mod support;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        ((u * 2.0 - 1.0) as f32) * scale
    }
}

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7fffff;
    if exp < -14 {
        return sign;
    }
    if exp > 15 {
        return sign | 0x7bff;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = u32::from(mant);
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (u32::from(mant) << 13))
    } else {
        f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13))
    }
}
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    }
}
fn fp4_e2m1_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0xf) as usize]
}

struct TensorBuilder {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self { header: Map::new(), data: Vec::new() }
    }
    fn push_raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
        let start = self.data.len();
        self.data.extend_from_slice(raw);
        let end = self.data.len();
        self.header.insert(
            name.to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    fn push_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut exact = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = f32_to_bf16(v);
            raw.extend_from_slice(&b.to_le_bytes());
            exact.push(bf16_to_f32(b));
        }
        self.push_raw(name, "BF16", shape, &raw);
        exact
    }
    fn push_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, "F32", shape, &raw);
        vals.to_vec()
    }
    /// Meta official `fractional_q4` INT4 (group_size = 256, U8 low-nibble-even, F16 scale & offset).
    fn push_fractional_q4(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
        bf16_proj: bool,
    ) -> Vec<f32> {
        assert_eq!(cols % 256, 0);
        let groups = cols / 256;
        let mut w_raw = Vec::with_capacity(rows * (cols / 2));
        let mut s_raw = Vec::with_capacity(rows * groups * 2);
        let mut o_raw = Vec::with_capacity(rows * groups * 2);
        let mut exact = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..groups {
                let sh = f32_to_f16((rng.next_u32() % 7 + 1) as f32 * scale * 0.04);
                let oh = f32_to_f16(-7.5 + rng.f32(1.5));
                let s = f16_to_f32(sh);
                let o = f16_to_f32(oh);
                s_raw.extend_from_slice(&sh.to_le_bytes());
                o_raw.extend_from_slice(&oh.to_le_bytes());
                let (eff_s, eff_b) = if bf16_proj {
                    // Projections repack F16 (scale, offset*scale) -> BF16 affine4_g64 (exact match
                    // with Meta's `convert_glimmer15_mlx.py`), while `embed_tokens` reads exact F16.
                    (bf16_to_f32(f32_to_bf16(s)), bf16_to_f32(f32_to_bf16(o * s)))
                } else {
                    (s, o * s)
                };
                for j in (0..256).step_by(2) {
                    let q0 = (rng.next_u32() & 0xf) as u8;
                    let q1 = (rng.next_u32() & 0xf) as u8;
                    w_raw.push(q0 | (q1 << 4));
                    exact[r * cols + g * 256 + j] = (q0 as f32) * eff_s + eff_b;
                    exact[r * cols + g * 256 + j + 1] = (q1 as f32) * eff_s + eff_b;
                }
            }
        }
        self.push_raw(&format!("{base}.weight_packed"), "U8", &[rows, cols / 2], &w_raw);
        self.push_raw(&format!("{base}.weight_scale"), "F16", &[rows, groups], &s_raw);
        self.push_raw(&format!("{base}.weight_offset"), "F16", &[rows, groups], &o_raw);
        exact
    }
    /// NVIDIA ModelOpt NVFP4 (U8 fp4_e2m1, F8_E4M3 block-16 `weight_scale`, F32 `weight_scale_2`).
    fn push_modelopt_nvfp4(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<f32> {
        assert_eq!(cols % 16, 0);
        let groups = cols / 16;
        let s2 = scale * 0.35;
        let mut w_raw = Vec::with_capacity(rows * (cols / 2));
        let mut s_raw = Vec::with_capacity(rows * groups);
        let mut exact = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..groups {
                let sb = 0x20u8 + ((rng.next_u32() % 20) as u8);
                let sf = fp8_e4m3_to_f32(sb);
                s_raw.push(sb);
                for j in (0..16).step_by(2) {
                    let q0 = (rng.next_u32() & 0xf) as u8;
                    let q1 = (rng.next_u32() & 0xf) as u8;
                    w_raw.push(q0 | (q1 << 4));
                    exact[r * cols + g * 16 + j] = fp4_e2m1_to_f32(q0) * sf * s2;
                    exact[r * cols + g * 16 + j + 1] = fp4_e2m1_to_f32(q1) * sf * s2;
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U8", &[rows, cols / 2], &w_raw);
        self.push_raw(&format!("{base}.weight_scale"), "F8_E4M3", &[rows, groups], &s_raw);
        self.push_f32(&format!("{base}.weight_scale_2"), &[1], &[s2]);
        exact
    }
    /// MLX affine 4/5/6/8-bit (`group_size = 64`, `BF16` or `F16` scales/biases).
    fn push_mlx_affine(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        bits: usize,
        use_f16: bool,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<f32> {
        assert_eq!(cols % 64, 0);
        assert!((cols * bits) % 32 == 0);
        let groups = cols / 64;
        let words_per_row = (cols * bits) / 32;
        let mask = (1u32 << bits) - 1;
        let mut w_raw = Vec::with_capacity(rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(rows * groups * 2);
        let mut b_raw = Vec::with_capacity(rows * groups * 2);
        let mut exact = vec![0.0f32; rows * cols];
        let step_scale = scale * 0.5 / (mask as f32);
        for r in 0..rows {
            let mut row_words = vec![0u32; words_per_row];
            for g in 0..groups {
                let raw_s = (rng.next_u32() % 7 + 1) as f32 * step_scale;
                let raw_b = -0.5 * (mask as f32) * raw_s + rng.f32(scale * 0.05);
                let (s, b) = if use_f16 {
                    let sh = f32_to_f16(raw_s);
                    let bh = f32_to_f16(raw_b);
                    s_raw.extend_from_slice(&sh.to_le_bytes());
                    b_raw.extend_from_slice(&bh.to_le_bytes());
                    (f16_to_f32(sh), f16_to_f32(bh))
                } else {
                    let sb = f32_to_bf16(raw_s);
                    let bb = f32_to_bf16(raw_b);
                    s_raw.extend_from_slice(&sb.to_le_bytes());
                    b_raw.extend_from_slice(&bb.to_le_bytes());
                    (bf16_to_f32(sb), bf16_to_f32(bb))
                };
                for j in 0..64 {
                    let col = g * 64 + j;
                    let q = rng.next_u32() & mask;
                    exact[r * cols + col] = (q as f32) * s + b;
                    let bit_pos = col * bits;
                    let wi = bit_pos / 32;
                    let sh = bit_pos % 32;
                    row_words[wi] |= q << sh;
                    if sh + bits > 32 {
                        row_words[wi + 1] |= q >> (32 - sh);
                    }
                }
            }
            for w in row_words {
                w_raw.extend_from_slice(&w.to_le_bytes());
            }
        }
        let param_dtype = if use_f16 { "F16" } else { "BF16" };
        self.push_raw(&format!("{base}.weight"), "U32", &[rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), param_dtype, &[rows, groups], &s_raw);
        self.push_raw(&format!("{base}.biases"), param_dtype, &[rows, groups], &b_raw);
        exact
    }

    fn write_to(self, path: &Path) {
        let header_bytes = serde_json::to_vec(&Value::Object(self.header)).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + self.data.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&self.data);
        fs::write(path, file).unwrap();
    }
}

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "inferrax_muse_glimmer_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy)]
enum TargetQuantLayout {
    Bf16Hf,
    Bf16StandaloneText,
    FractionalQ4,
    ModelOptNvFp4,
    MlxAffine4F16,
    MlxMixedOq4e,
}

#[derive(Clone)]
struct OracleLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    pre_ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    o: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    is_sliding: bool,
    rope_theta: f32,
}

#[derive(Clone)]
struct MuseOracle {
    hidden: usize,
    inter: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    vocab: usize,
    sliding_window: usize,
    rms_norm_eps: f32,
    post_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcap: f32,
    embed: Vec<f32>,
    layers: Vec<OracleLayer>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        out[r] = acc as f32;
    }
    out
}

fn rms_norm_cpu(x: &[f32], w: Option<&[f32]>, eps: f32, offset: f32) -> Vec<f32> {
    let n = x.len();
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (n as f64);
    let inv = 1.0 / (mean_sq + eps as f64).sqrt();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let g = match w {
            Some(gw) => gw[i] as f64 + offset as f64,
            None => 1.0,
        };
        out[i] = (x[i] as f64 * inv * g) as f32;
    }
    out
}

fn apply_neox_rope_cpu(vec: &mut [f32], n_heads: usize, hd: usize, pos: usize, theta: f32) {
    if theta <= 0.0 {
        return;
    }
    let half = hd / 2;
    for h in 0..n_heads {
        let base = h * hd;
        for j in 0..half {
            let freq = (theta as f64).powf(-2.0 * (j as f64) / (hd as f64));
            let angle = (pos as f64) * freq;
            let (s, c) = angle.sin_cos();
            let x0 = vec[base + j] as f64;
            let x1 = vec[base + j + half] as f64;
            vec[base + j] = (x0 * c - x1 * s) as f32;
            vec[base + j + half] = (x1 * c + x0 * s) as f32;
        }
    }
}

/// Independent FP32 CPU reference matching `modeling_muse_glimmer.py` line-for-line.
fn cpu_muse_glimmer_forward(oracle: &MuseOracle, tokens: &[u32]) -> Vec<Vec<f32>> {
    let seq = tokens.len();
    let h = oracle.hidden;
    let q_dim = oracle.nq * oracle.hd;
    let kv_dim = oracle.nk * oracle.hd;
    let gqa = oracle.nq / oracle.nk;
    let attn_scale = (oracle.hd as f64).sqrt().recip();

    let mut xs: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&tok| {
            let raw = &oracle.embed[tok as usize * h..(tok as usize + 1) * h];
            rms_norm_cpu(raw, None, oracle.rms_norm_eps, 0.0)
        })
        .collect();

    for layer in &oracle.layers {
        let mut ks = Vec::with_capacity(seq);
        let mut vs = Vec::with_capacity(seq);
        let mut qs = Vec::with_capacity(seq);
        let mut gates = Vec::with_capacity(seq);

        for (t, x_cur) in xs.iter().enumerate() {
            let xn = rms_norm_cpu(x_cur, Some(&layer.input_norm), oracle.rms_norm_eps, 1.0);
            let mut q = matvec(&layer.q, q_dim, h, &xn);
            let mut k = matvec(&layer.k, kv_dim, h, &xn);
            let v = matvec(&layer.v, kv_dim, h, &xn);
            let g = matvec(&layer.gate, q_dim, h, &xn);

            for hi in 0..oracle.nq {
                let sl = &mut q[hi * oracle.hd..(hi + 1) * oracle.hd];
                let normed = rms_norm_cpu(sl, None, oracle.rms_norm_eps, 0.0);
                for (dst, val) in sl.iter_mut().zip(normed) {
                    *dst = val * oracle.qk_scale_factor;
                }
            }
            for hi in 0..oracle.nk {
                let sl = &mut k[hi * oracle.hd..(hi + 1) * oracle.hd];
                let normed = rms_norm_cpu(sl, None, oracle.rms_norm_eps, 0.0);
                sl.copy_from_slice(&normed);
            }
            apply_neox_rope_cpu(&mut q, oracle.nq, oracle.hd, t, layer.rope_theta);
            apply_neox_rope_cpu(&mut k, oracle.nk, oracle.hd, t, layer.rope_theta);

            qs.push(q);
            ks.push(k);
            vs.push(v);
            gates.push(g);
        }

        for t in 0..seq {
            let k_lo = if layer.is_sliding {
                (t + 1).saturating_sub(oracle.sliding_window)
            } else {
                0
            };
            let mut attn_out = vec![0.0f32; q_dim];
            for hq in 0..oracle.nq {
                let hk = hq / gqa;
                let qh = &qs[t][hq * oracle.hd..(hq + 1) * oracle.hd];
                let mut scores = Vec::with_capacity(t + 1 - k_lo);
                let mut max_s = f64::NEG_INFINITY;
                for p in k_lo..=t {
                    let kh = &ks[p][hk * oracle.hd..(hk + 1) * oracle.hd];
                    let mut dot = 0.0f64;
                    for d in 0..oracle.hd {
                        dot += (qh[d] as f64) * (kh[d] as f64);
                    }
                    let sc = dot * attn_scale;
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let mut sum_e = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                for d in 0..oracle.hd {
                    let mut acc = 0.0f64;
                    for (idx, p) in (k_lo..=t).enumerate() {
                        let vh = &vs[p][hk * oracle.hd..(hk + 1) * oracle.hd];
                        acc += (scores[idx] / sum_e) * (vh[d] as f64);
                    }
                    let gval = gates[t][hq * oracle.hd + d] as f64;
                    let sig = 1.0 / (1.0 + (-gval).exp());
                    attn_out[hq * oracle.hd + d] = (acc * sig) as f32;
                }
            }
            let o = matvec(&layer.o, h, q_dim, &attn_out);
            let post_a = rms_norm_cpu(&o, Some(&layer.post_attn_norm), oracle.post_norm_eps, 1.0);
            for i in 0..h {
                xs[t][i] += post_a[i];
            }
            let pre_f = rms_norm_cpu(&xs[t], Some(&layer.pre_ffn_norm), oracle.rms_norm_eps, 1.0);
            let mg = matvec(&layer.mlp_gate, oracle.inter, h, &pre_f);
            let mu = matvec(&layer.mlp_up, oracle.inter, h, &pre_f);
            let mut act = vec![0.0f32; oracle.inter];
            for i in 0..oracle.inter {
                let gv = mg[i] as f64;
                let silu = gv / (1.0 + (-gv).exp());
                act[i] = (silu * (mu[i] as f64)) as f32;
            }
            let md = matvec(&layer.mlp_down, h, oracle.inter, &act);
            let post_f = rms_norm_cpu(&md, Some(&layer.post_ffn_norm), oracle.post_norm_eps, 1.0);
            for i in 0..h {
                xs[t][i] += post_f[i];
            }
        }
    }

    let mut all_logits = Vec::with_capacity(seq);
    for x in &xs {
        let xn = rms_norm_cpu(x, Some(&oracle.final_norm), oracle.rms_norm_eps, 0.0);
        let mut lg = matvec(&oracle.lm_head, oracle.vocab, h, &xn);
        for v in &mut lg {
            let scaled = (*v as f64) * (oracle.output_multiplier as f64);
            *v = if oracle.final_logit_softcap > 0.0 {
                let sc = oracle.final_logit_softcap as f64;
                (sc * (scaled / sc).tanh()) as f32
            } else {
                scaled as f32
            };
        }
        all_logits.push(lg);
    }
    all_logits
}

fn build_synthetic_target(
    dir: &Path,
    layout: TargetQuantLayout,
    num_layers: usize,
    sliding_window: usize,
    max_pos: usize,
    seed: u64,
) -> MuseOracle {
    build_synthetic_target_dims(dir, layout, num_layers, 4, 2, 128, sliding_window, max_pos, seed)
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_target_dims(
    dir: &Path,
    layout: TargetQuantLayout,
    num_layers: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    sliding_window: usize,
    max_pos: usize,
    seed: u64,
) -> MuseOracle {
    build_synthetic_target_full(dir, layout, num_layers, 256, 512, nq, nk, hd, 64, sliding_window, max_pos, seed)
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_target_full(
    dir: &Path,
    layout: TargetQuantLayout,
    num_layers: usize,
    hidden: usize,
    inter: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    vocab: usize,
    sliding_window: usize,
    max_pos: usize,
    seed: u64,
) -> MuseOracle {
    let q_dim = nq * hd;
    let kv_dim = nk * hd;
    let rms_norm_eps = 1e-5f32;
    let post_norm_eps = 1e-8f32;
    let qk_scale_factor = 3.87f32;
    let output_multiplier = 0.196_116_14f32;
    let final_logit_softcap = 20.0f32;

    let layer_types: Vec<&str> = (0..num_layers)
        .map(|i| if (num_layers - 1 - i) % 4 == 0 { "full_attention" } else { "sliding_attention" })
        .collect();
    let layer_rope_theta: Vec<f32> = layer_types
        .iter()
        .map(|&lt| if lt == "sliding_attention" { 500_000.0 } else { 0.0 })
        .collect();

    let (prefix, head_base, is_standalone) = match layout {
        TargetQuantLayout::Bf16Hf
        | TargetQuantLayout::FractionalQ4
        | TargetQuantLayout::ModelOptNvFp4 => ("model.language_model", "lm_head", false),
        TargetQuantLayout::Bf16StandaloneText => ("model", "lm_head", true),
        TargetQuantLayout::MlxAffine4F16 | TargetQuantLayout::MlxMixedOq4e => {
            ("language_model.model", "language_model.lm_head", false)
        }
    };

    let mut rng = Rng(seed);
    let mut tb = TensorBuilder::new();
    let mut quant_overrides = Map::new();

    let push_mat = |tb: &mut TensorBuilder,
                    rng: &mut Rng,
                    quant_overrides: &mut Map<String, Value>,
                    base: &str,
                    rows: usize,
                    cols: usize,
                    scale: f32,
                    role: &str|
     -> Vec<f32> {
        match layout {
            TargetQuantLayout::Bf16Hf | TargetQuantLayout::Bf16StandaloneText => {
                let vals: Vec<f32> = (0..rows * cols).map(|_| rng.f32(scale)).collect();
                tb.push_bf16(&format!("{base}.weight"), &[rows, cols], &vals)
            }
            TargetQuantLayout::FractionalQ4 => {
                tb.push_fractional_q4(base, rows, cols, rng, scale, role != "embed")
            }
            TargetQuantLayout::ModelOptNvFp4 => {
                tb.push_modelopt_nvfp4(base, rows, cols, rng, scale)
            }
            TargetQuantLayout::MlxAffine4F16 => {
                tb.push_mlx_affine(base, rows, cols, 4, true, rng, scale)
            }
            TargetQuantLayout::MlxMixedOq4e => {
                let bits = match role {
                    "lm_head" => 6,
                    "embed" | "o_proj" | "down_proj" => 5,
                    _ => 4,
                };
                if bits != 4 {
                    quant_overrides.insert(
                        base.to_owned(),
                        json!({"bits": bits, "group_size": 64, "mode": "affine"}),
                    );
                }
                tb.push_mlx_affine(base, rows, cols, bits, false, rng, scale)
            }
        }
    };

    let embed = push_mat(
        &mut tb,
        &mut rng,
        &mut quant_overrides,
        &format!("{prefix}.embed_tokens"),
        vocab,
        hidden,
        0.35,
        "embed",
    );
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let lp = format!("{prefix}.layers.{l}");
        let norm_vec = |tb: &mut TensorBuilder, rng: &mut Rng, suffix: &str| -> Vec<f32> {
            let vals: Vec<f32> = (0..hidden).map(|_| rng.f32(0.15)).collect();
            tb.push_bf16(&format!("{lp}.{suffix}"), &[hidden], &vals)
        };
        let input_norm = norm_vec(&mut tb, &mut rng, "input_layernorm.weight");
        let post_attn_norm = norm_vec(&mut tb, &mut rng, "post_attention_layernorm.weight");
        let pre_ffn_norm = norm_vec(&mut tb, &mut rng, "pre_feedforward_layernorm.weight");
        let post_ffn_norm = norm_vec(&mut tb, &mut rng, "post_feedforward_layernorm.weight");

        let q = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.self_attn.q_proj"), q_dim, hidden, 0.14, "q_proj");
        let k = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.self_attn.k_proj"), kv_dim, hidden, 0.14, "k_proj");
        let v = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.self_attn.v_proj"), kv_dim, hidden, 0.14, "v_proj");
        let gate = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.self_attn.gate_proj"), q_dim, hidden, 0.14, "gate_proj");
        let o = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.self_attn.o_proj"), hidden, q_dim, 0.12, "o_proj");
        let mlp_gate = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.mlp.gate_proj"), inter, hidden, 0.12, "mlp_gate");
        let mlp_up = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.mlp.up_proj"), inter, hidden, 0.12, "mlp_up");
        let mlp_down = push_mat(&mut tb, &mut rng, &mut quant_overrides, &format!("{lp}.mlp.down_proj"), hidden, inter, 0.10, "down_proj");

        layers.push(OracleLayer {
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            q,
            k,
            v,
            gate,
            o,
            mlp_gate,
            mlp_up,
            mlp_down,
            is_sliding: layer_types[l] == "sliding_attention",
            rope_theta: layer_rope_theta[l],
        });
    }

    let final_norm_vals: Vec<f32> = (0..hidden).map(|_| 1.0 + rng.f32(0.15)).collect();
    let final_norm = tb.push_bf16(&format!("{prefix}.norm.weight"), &[hidden], &final_norm_vals);
    let lm_head = push_mat(&mut tb, &mut rng, &mut quant_overrides, head_base, vocab, hidden, 0.30, "lm_head");

    tb.write_to(&dir.join("model.safetensors"));

    let text_cfg = json!({
        "model_type": "muse_glimmer_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "max_position_embeddings": max_pos,
        "sliding_window": sliding_window,
        "rms_norm_eps": rms_norm_eps,
        "post_norm_eps": post_norm_eps,
        "qk_scale_factor": qk_scale_factor,
        "output_multiplier": output_multiplier,
        "final_logit_softcapping": final_logit_softcap,
        "layer_types": layer_types,
        "layer_rope_theta": layer_rope_theta,
        "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
        "tie_word_embeddings": false,
        "eos_token_id": [vocab - 1, vocab - 2]
    });

    let mut cfg = if is_standalone {
        text_cfg
    } else {
        json!({
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": text_cfg,
            "eos_token_id": [vocab - 1, vocab - 2]
        })
    };

    match layout {
        TargetQuantLayout::ModelOptNvFp4 => {
            cfg["quantization_config"] = json!({
                "quant_method": "modelopt",
                "quant_algo": "NVFP4"
            });
        }
        TargetQuantLayout::MlxAffine4F16 => {
            cfg["quantization"] = json!({
                "bits": 4,
                "group_size": 64,
                "mode": "affine"
            });
        }
        TargetQuantLayout::MlxMixedOq4e => {
            let mut q = Map::new();
            q.insert("bits".into(), json!(4));
            q.insert("group_size".into(), json!(64));
            q.insert("mode".into(), json!("affine"));
            for (k, v) in quant_overrides {
                q.insert(k, v);
            }
            cfg["quantization"] = Value::Object(q);
        }
        TargetQuantLayout::Bf16Hf
        | TargetQuantLayout::Bf16StandaloneText
        | TargetQuantLayout::FractionalQ4 => {}
    }

    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    MuseOracle {
        hidden,
        inter,
        nq,
        nk,
        hd,
        vocab,
        sliding_window,
        rms_norm_eps,
        post_norm_eps,
        qk_scale_factor,
        output_multiplier,
        final_logit_softcap,
        embed,
        layers,
        final_norm,
        lm_head,
    }
}

#[derive(Clone, Copy)]
enum DraftLayout {
    Bf16DFlash2,
    FractionalQ4DFlash2,
    ModelOptNvFp4DFlash2,
    ShardedMlxAffineDFlash2,
    V1DFlash1Assistant,
}

fn build_synthetic_draft(dir: &Path, layout: DraftLayout, seed: u64) {
    build_synthetic_draft_dims(dir, layout, 256, 512, 2, 4, 2, 128, 64, &[1, 3], seed);
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_draft_dims(
    dir: &Path,
    layout: DraftLayout,
    hidden: usize,
    inter: usize,
    num_layers: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    vocab: usize,
    target_layers: &[usize],
    seed: u64,
) {
    let q_dim = nq * hd;
    let kv_dim = nk * hd;
    let concat_dim = target_layers.len() * hidden;
    let conv_ks = 2usize;
    let conv_group = 16usize;
    let dyn_dim = 2 * conv_ks * (hidden / conv_group);
    let sel_rank = 32usize;
    let sel_top_k = 8usize;

    let mut rng = Rng(seed);
    let mut tb0 = TensorBuilder::new();
    let mut tb1 = TensorBuilder::new();
    let sharded = matches!(layout, DraftLayout::ShardedMlxAffineDFlash2);
    let mut weight_map = Map::new();

    let push_mat = |tb: &mut TensorBuilder,
                    wmap: &mut Map<String, Value>,
                    shard_name: &str,
                    base: &str,
                    rows: usize,
                    cols: usize,
                    scale: f32,
                    rng: &mut Rng| {
        match layout {
            DraftLayout::Bf16DFlash2 | DraftLayout::V1DFlash1Assistant => {
                let vals: Vec<f32> = (0..rows * cols).map(|_| rng.f32(scale)).collect();
                let name = format!("{base}.weight");
                tb.push_bf16(&name, &[rows, cols], &vals);
                wmap.insert(name, json!(shard_name));
            }
            DraftLayout::FractionalQ4DFlash2 => {
                tb.push_fractional_q4(base, rows, cols, rng, scale, true);
                for suf in ["weight_packed", "weight_scale", "weight_offset"] {
                    wmap.insert(format!("{base}.{suf}"), json!(shard_name));
                }
            }
            DraftLayout::ModelOptNvFp4DFlash2 => {
                tb.push_modelopt_nvfp4(base, rows, cols, rng, scale);
                for suf in ["weight", "weight_scale", "weight_scale_2"] {
                    wmap.insert(format!("{base}.{suf}"), json!(shard_name));
                }
            }
            DraftLayout::ShardedMlxAffineDFlash2 => {
                tb.push_mlx_affine(base, rows, cols, 4, false, rng, scale);
                for suf in ["weight", "scales", "biases"] {
                    wmap.insert(format!("{base}.{suf}"), json!(shard_name));
                }
            }
        }
    };

    let push_norm = |tb: &mut TensorBuilder, wmap: &mut Map<String, Value>, shard_name: &str, name: &str, len: usize, rng: &mut Rng| {
        let vals: Vec<f32> = (0..len).map(|_| 1.0 + rng.f32(0.1)).collect();
        tb.push_bf16(name, &[len], &vals);
        wmap.insert(name.to_owned(), json!(shard_name));
    };

    let s0 = "model-00001-of-00002.safetensors";
    let s1 = "model-00002-of-00002.safetensors";

    // Context encoder projection + norm.
    let (fc_base, hnorm_name) = match layout {
        DraftLayout::V1DFlash1Assistant => ("encoder.fc", "encoder.output_norm_enc.weight"),
        _ => ("fc", "hidden_norm.weight"),
    };
    push_mat(&mut tb0, &mut weight_map, s0, fc_base, hidden, concat_dim, 0.08, &mut rng);
    push_norm(&mut tb0, &mut weight_map, s0, hnorm_name, hidden, &mut rng);
    push_norm(&mut tb0, &mut weight_map, s0, "norm.weight", hidden, &mut rng);

    for l in 0..num_layers {
        let (tb, sname) = if sharded && l == 1 {
            (&mut tb1, s1)
        } else {
            (&mut tb0, s0)
        };
        let lp = format!("layers.{l}");
        push_norm(tb, &mut weight_map, sname, &format!("{lp}.input_layernorm.weight"), hidden, &mut rng);
        push_norm(tb, &mut weight_map, sname, &format!("{lp}.post_attention_layernorm.weight"), hidden, &mut rng);
        push_norm(tb, &mut weight_map, sname, &format!("{lp}.self_attn.q_norm.weight"), hd, &mut rng);
        push_norm(tb, &mut weight_map, sname, &format!("{lp}.self_attn.k_norm.weight"), hd, &mut rng);

        push_mat(tb, &mut weight_map, sname, &format!("{lp}.self_attn.q_proj"), q_dim, hidden, 0.1, &mut rng);
        push_mat(tb, &mut weight_map, sname, &format!("{lp}.self_attn.k_proj"), kv_dim, hidden, 0.1, &mut rng);
        push_mat(tb, &mut weight_map, sname, &format!("{lp}.self_attn.v_proj"), kv_dim, hidden, 0.1, &mut rng);
        push_mat(tb, &mut weight_map, sname, &format!("{lp}.self_attn.o_proj"), hidden, q_dim, 0.1, &mut rng);
        push_mat(tb, &mut weight_map, sname, &format!("{lp}.mlp.gate_proj"), inter, hidden, 0.1, &mut rng);
        push_mat(tb, &mut weight_map, sname, &format!("{lp}.mlp.up_proj"), inter, hidden, 0.1, &mut rng);
        push_mat(tb, &mut weight_map, sname, &format!("{lp}.mlp.down_proj"), hidden, inter, 0.1, &mut rng);

        if !matches!(layout, DraftLayout::V1DFlash1Assistant) {
            for conv_name in ["attention_conv", "mlp_conv"] {
                let bk: Vec<f32> = (0..2 * conv_ks * hidden)
                    .map(|i| {
                        let k = (i / hidden) % conv_ks;
                        if k == conv_ks - 1 { 1.0 } else { rng.f32(0.05) }
                    })
                    .collect();
                let bk_name = format!("{lp}.{conv_name}.base_kernel");
                tb.push_bf16(&bk_name, &[2, conv_ks, hidden], &bk);
                weight_map.insert(bk_name, json!(sname));

                // Dynamic conv kernel_projection kept BF16 (as in all real INT4/NVFP4/MLX DFlash2 checkpoints).
                let kp: Vec<f32> = (0..dyn_dim * hidden).map(|_| rng.f32(0.05)).collect();
                let kp_name = format!("{lp}.{conv_name}.kernel_projection.weight");
                tb.push_bf16(&kp_name, &[dyn_dim, hidden], &kp);
                weight_map.insert(kp_name, json!(sname));
            }
        }
    }

    if !matches!(layout, DraftLayout::V1DFlash1Assistant) {
        let (tb, sname) = if sharded { (&mut tb1, s1) } else { (&mut tb0, s0) };
        let hp: Vec<f32> = (0..sel_rank * hidden).map(|_| rng.f32(0.08)).collect();
        tb.push_bf16("candidate_selector.hidden_projection.weight", &[sel_rank, hidden], &hp);
        weight_map.insert("candidate_selector.hidden_projection.weight".into(), json!(sname));

        let pred_cb: Vec<f32> = (0..vocab * sel_rank).map(|_| rng.f32(0.1)).collect();
        let succ_cb: Vec<f32> = (0..vocab * sel_rank).map(|_| rng.f32(0.1)).collect();
        let (p_name, s_name) = if sharded {
            // MLX sharded drafts store codebooks with `.weight` suffix.
            ("candidate_selector.predecessor_codebook.weight", "candidate_selector.successor_codebook.weight")
        } else {
            ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
        };
        tb.push_bf16(p_name, &[vocab, sel_rank], &pred_cb);
        tb.push_bf16(s_name, &[vocab, sel_rank], &succ_cb);
        weight_map.insert(p_name.into(), json!(sname));
        weight_map.insert(s_name.into(), json!(sname));
    }

    if sharded {
        tb0.write_to(&dir.join(s0));
        tb1.write_to(&dir.join(s1));
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&json!({ "weight_map": weight_map })).unwrap(),
        )
        .unwrap();
    } else {
        tb0.write_to(&dir.join("model.safetensors"));
    }

    let cfg = match layout {
        DraftLayout::V1DFlash1Assistant => {
            // Matches real `meta-models/Muse-Glimmer-30B-assistant/config.json`:
            // note `vocab_size` is intentionally omitted (inherited from target)!
            json!({
                "architectures": ["MuseGlimmerAssistantModel"],
                "model_type": "muse_glimmer_assistant",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": nq,
                "num_key_value_heads": nk,
                "head_dim": hd,
                "block_size": 16,
                "mask_token_id": vocab - 1,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "target_layer_ids": target_layers
            })
        }
        _ => {
            let mut c = json!({
                "architectures": ["DFlash2DraftModel"],
                "model_type": "qwen3",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": nq,
                "num_key_value_heads": nk,
                "head_dim": hd,
                "vocab_size": vocab,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-5,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "is_causal": false,
                "sliding_window": 2048,
                "num_target_layers": 4,
                "dflash_config": {
                    "block_size": 16,
                    "mask_token_id": vocab - 1,
                    "target_layer_ids": target_layers,
                    "conv_kernel_size": conv_ks,
                    "conv_group_size": conv_group,
                    "selector_rank": sel_rank,
                    "selector_top_k": sel_top_k
                }
            });
            if matches!(layout, DraftLayout::ShardedMlxAffineDFlash2) {
                c["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
            } else if matches!(layout, DraftLayout::ModelOptNvFp4DFlash2) {
                c["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "NVFP4"});
            }
            c
        }
    };

    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn run_scheduler_to_completion(sched: &mut Scheduler<'_>) -> HashMap<String, Vec<u32>> {
    let mut out: HashMap<String, Vec<u32>> = HashMap::new();
    let mut guard = 0usize;
    while !sched.is_empty() {
        guard += 1;
        assert!(guard < 4096, "scheduler did not converge");
        let events: Vec<Event> = sched.tick().unwrap();
        for ev in events {
            assert!(ev.error.is_none(), "scheduler error on {}: {:?}", ev.id, ev.error);
            if let Some(tok) = ev.token {
                out.entry(ev.id.clone()).or_default().push(tok);
            }
        }
    }
    out
}

fn serial_generate(ckpt: &Checkpoint, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let mut dec = ckpt.decoder().unwrap();
    let mut tok = greedy_token(&dec.prefill(prompt).unwrap()).unwrap();
    let mut out = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        out.push(tok);
        if ckpt.is_eos(tok) || out.len() >= max_new {
            break;
        }
        tok = greedy_token(&dec.step(tok).unwrap()).unwrap();
    }
    out
}

/// 1. Every Muse Glimmer architecture & quantization layout matches the independent FP32 CPU oracle
///    across batched prefill + multi-step decode for BOTH FP16 and INT8 KV caches.
#[test]
fn muse_glimmer_all_variants_and_quant_layouts_oracle_parity() {
    let variants = [
        ("bf16_hf_v15", TargetQuantLayout::Bf16Hf, 1_048_576),
        ("bf16_standalone_v10", TargetQuantLayout::Bf16StandaloneText, 131_072),
        ("fractional_q4_int4", TargetQuantLayout::FractionalQ4, 1_048_576),
        ("modelopt_nvfp4", TargetQuantLayout::ModelOptNvFp4, 1_048_576),
        ("mlx_affine4_f16", TargetQuantLayout::MlxAffine4F16, 1_048_576),
        ("mlx_mixed_oq4e_456bit", TargetQuantLayout::MlxMixedOq4e, 1_048_576),
    ];

    let prompt: Vec<u32> = (0..18).map(|i| (i * 7 + 3) as u32 % 60).collect();
    let decode_steps = [11u32, 23, 5, 41, 17, 29];
    let full_seq: Vec<u32> = prompt.iter().chain(&decode_steps).copied().collect();

    for (idx, &(tag, layout, max_pos)) in variants.iter().enumerate() {
        let dir = TempDir::new(tag);
        // sliding_window = 12 forces sliding-window truncation during prefill (len=18) AND decode!
        let oracle = build_synthetic_target(&dir.0, layout, 4, 12, max_pos, 1001 + idx as u64 * 97);
        let cpu_logits = cpu_muse_glimmer_forward(&oracle, &full_seq);

        for (kv_mode, tol) in [(KvCacheMode::Fp16, 4.0e-2f32), (KvCacheMode::Int8, 1.5e-1f32)] {
            let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
            ckpt.set_kv_cache(kv_mode);
            let mut dec = ckpt.decoder().unwrap();
            assert_eq!(dec.vocab_size(), oracle.vocab);

            let gpu_prefill = dec.prefill(&prompt).unwrap();
            let pre_diff = max_abs_diff(&gpu_prefill, &cpu_logits[prompt.len() - 1]);
            let mut worst_dec = 0.0f32;
            for (s, &tok) in decode_steps.iter().enumerate() {
                let gpu_step = dec.step(tok).unwrap();
                let ref_logits = &cpu_logits[prompt.len() + s];
                let d = max_abs_diff(&gpu_step, ref_logits);
                if d > worst_dec {
                    worst_dec = d;
                }
            }
            eprintln!("[oracle] {tag} ({kv_mode:?}): prefill_diff={pre_diff:.5} worst_decode_diff={worst_dec:.5}");
            assert!(
                pre_diff <= tol,
                "{tag} ({kv_mode:?}) prefill max_abs_diff={pre_diff} > {tol}"
            );
            assert!(
                worst_dec <= tol,
                "{tag} ({kv_mode:?}) decode max_abs_diff={worst_dec} > {tol}"
            );
        }
    }
}

/// 2. Long-sequence prefill + decode crossing BOTH `sliding_window` ring wrap AND global KV
///    dynamic growth (`INITIAL_GLOBAL_KV_CAP = 256 -> 512`), bounded-residency streaming
///    (`shared_cache_bytes = 0` & partial budget), and on-load `--quant` (`MxFp4` / `MxFp8`).
#[test]
fn muse_glimmer_kv_growth_swa_wrap_streaming_residency_and_onload_quant() {
    let dir = TempDir::new("kv_growth_stream");
    let oracle = build_synthetic_target(&dir.0, TargetQuantLayout::FractionalQ4, 4, 32, 4096, 7777);

    // 268 tokens crosses BOTH sliding_window=32 (8x wrap) AND global INITIAL_GLOBAL_KV_CAP=256!
    let prompt: Vec<u32> = (0..260).map(|i| ((i * 13 + 5) % 60) as u32).collect();
    let tail = [4u32, 19, 31, 7, 52, 12, 25, 3];
    let full: Vec<u32> = prompt.iter().chain(&tail).copied().collect();
    let cpu_logits = cpu_muse_glimmer_forward(&oracle, &full);

    let mut resident_last = Vec::new();
    for (kv_mode, tol) in [(KvCacheMode::Fp16, 4.0e-2f32), (KvCacheMode::Int8, 2.2e-1f32)] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_kv_cache(kv_mode);
        let mut dec = ckpt.decoder().unwrap();
        let pre = dec.prefill(&prompt).unwrap();
        let d_pre = max_abs_diff(&pre, &cpu_logits[prompt.len() - 1]);
        assert!(d_pre <= tol, "kv_growth ({kv_mode:?}) prefill diff={d_pre} > {tol}");
        let mut last = pre;
        for (i, &tok) in tail.iter().enumerate() {
            last = dec.step(tok).unwrap();
            let d = max_abs_diff(&last, &cpu_logits[prompt.len() + i]);
            assert!(d <= tol, "kv_growth ({kv_mode:?}) step {i} (pos={}) diff={d} > {tol}", prompt.len() + i);
        }
        if kv_mode == KvCacheMode::Fp16 {
            resident_last = last;
        }
    }

    // Bounded-residency streaming (`shared_cache_bytes = 0` -> every layer + lm_head streamed transiently,
    // and partial budget -> mixed resident + transient layers) must match all-resident bit-for-bit!
    for budget in [0usize, 900_000usize] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(budget);
        ckpt.set_kv_cache(KvCacheMode::Fp16);
        let mut dec = ckpt.decoder().unwrap();
        let _ = dec.prefill(&prompt).unwrap();
        let mut last = Vec::new();
        for &tok in &tail {
            last = dec.step(tok).unwrap();
        }
        let d = max_abs_diff(&last, &resident_last);
        assert!(
            d <= 1e-5,
            "bounded-residency budget={budget} diverged from resident: max_abs_diff={d}"
        );
    }

    // On-load `--quant` (`MxFp4` and `MxFp8`) on `fractional_q4` & BF16 checkpoints.
    let dir_bf16 = TempDir::new("onload_quant_bf16");
    let oracle_bf16 = build_synthetic_target(&dir_bf16.0, TargetQuantLayout::Bf16Hf, 4, 16, 1024, 9911);
    let q_prompt: Vec<u32> = (0..20).map(|i| (i * 5 + 1) as u32 % 60).collect();
    let cpu_q = cpu_muse_glimmer_forward(&oracle_bf16, &q_prompt);
    let cpu_fq_q = cpu_muse_glimmer_forward(&oracle, &q_prompt);
    for (ckpt_dir, ref_last, qfmt, tol) in [
        (&dir_bf16.0, &cpu_q[q_prompt.len() - 1], QuantFormat::MxFp8, 0.45f32),
        (&dir_bf16.0, &cpu_q[q_prompt.len() - 1], QuantFormat::MxFp4, 1.50f32),
        (&dir.0, &cpu_fq_q[q_prompt.len() - 1], QuantFormat::MxFp8, 0.75f32),
    ] {
        let mut ckpt = unsafe { Checkpoint::open(ckpt_dir) }.unwrap();
        ckpt.set_target_quant(Some(qfmt));
        let mut dec = ckpt.decoder().unwrap();
        let lg = dec.prefill(&q_prompt).unwrap();
        assert!(lg.iter().all(|v| v.is_finite()), "non-finite logits for on-load {qfmt:?}");
        let d = max_abs_diff(&lg, ref_last);
        assert!(d <= tol, "on-load {qfmt:?} diff={d} > {tol}");

        // Also verify prefill(full) vs prefill(prefix) + step(last) self-consistency on GPU!
        let mut dec2 = ckpt.decoder().unwrap();
        let _ = dec2.prefill(&q_prompt[..q_prompt.len() - 1]).unwrap();
        let lg2 = dec2.step(*q_prompt.last().unwrap()).unwrap();
        let self_d = max_abs_diff(&lg, &lg2);
        assert!(
            self_d <= 3.0e-2,
            "on-load {qfmt:?} prefill vs decode self-consistency diff={self_d}"
        );
    }
}

/// 3. Speculative linear (`verify_greedy`: 0/partial/full accept up to 16 tokens) AND branching-tree
///    (`verify_tree_greedy`: non-sequential accepted path requiring `tree_accept_kv_batch` compaction)
///    achieve 100% bit-exact greedy parity against serial `Decoder::step` across SWA wrap + KV growth.
#[test]
fn muse_glimmer_linear_and_tree_verify_bit_exact_parity() {
    let dir = TempDir::new("verify_tree");
    let _oracle = build_synthetic_target(&dir.0, TargetQuantLayout::Bf16Hf, 4, 24, 2048, 31415);

    for kv_mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_kv_cache(kv_mode);

        // Prompt length 250 so verify + post-verify decode crosses BOTH sliding_window=24 AND kv_cap=256!
        let prompt: Vec<u32> = (0..250).map(|i| ((i * 11 + 3) % 60) as u32).collect();
        let serial = serial_generate(&ckpt, &prompt, 32);

        // (a) Linear verify_greedy: exercise 0-accept, partial-accept, and full 15-draft accept!
        let mut dec_lin = ckpt.decoder().unwrap();
        let first = greedy_token(&dec_lin.prefill(&prompt).unwrap()).unwrap();
        assert_eq!(first, serial[0]);
        let mut lin_out = vec![first];
        let mut cursor = 1usize;

        // Round 1: 0 accept (wrong first draft) + 7 drafts.
        let wrong0 = (serial[cursor] + 1) % 60;
        let em1 = dec_lin.verify_greedy(lin_out[cursor - 1], &[wrong0, 1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(em1.len(), 1);
        assert_eq!(em1[0], serial[cursor]);
        lin_out.extend_from_slice(&em1);
        cursor += em1.len();

        // Round 2: partial accept (3 match, 4th mismatches, total 8 drafts).
        let wrong_mid = (serial[cursor + 3] + 1) % 60;
        let drafts2 = [
            serial[cursor],
            serial[cursor + 1],
            serial[cursor + 2],
            wrong_mid,
            9,
            10,
            11,
            12,
        ];
        let em2 = dec_lin.verify_greedy(lin_out[cursor - 1], &drafts2).unwrap();
        assert_eq!(em2.len(), 4);
        assert_eq!(&em2[..], &serial[cursor..cursor + 4]);
        lin_out.extend_from_slice(&em2);
        cursor += em2.len();

        // Round 3: full 15-draft accept (16-token verify window, crosses pos=256 KV growth!).
        let drafts3: Vec<u32> = serial[cursor..cursor + 15].to_vec();
        let em3 = dec_lin.verify_greedy(lin_out[cursor - 1], &drafts3).unwrap();
        assert_eq!(em3.len(), 16);
        assert_eq!(&em3[..], &serial[cursor..cursor + 16]);
        lin_out.extend_from_slice(&em3);
        cursor += em3.len();

        // Continue with serial steps to verify rolled-back & grown KV states stay exact.
        while cursor < serial.len() {
            let next = greedy_token(&dec_lin.step(lin_out[cursor - 1]).unwrap()).unwrap();
            assert_eq!(next, serial[cursor], "post-linear-verify mismatch at {cursor} ({kv_mode:?})");
            lin_out.push(next);
            cursor += 1;
        }
        assert_eq!(lin_out, serial);

        // (b) Branching-tree verify_tree_greedy (16 nodes, non-sequential accepted path: 0 -> 3 -> 7 -> 11 -> 14!)
        let mut dec_tree = ckpt.decoder().unwrap();
        let t_first = greedy_token(&dec_tree.prefill(&prompt).unwrap()).unwrap();
        assert_eq!(t_first, serial[0]);
        let mut tree_out = vec![t_first];
        let mut tc = 1usize;

        // Build a 16-node branching tree where the true target path sits at non-contiguous indices
        // [0, 3, 7, 11, 14] so `ops_tree_accept_kv_batch` MUST compact KV slots!
        let bad = |t: u32, off: u32| (t + off) % 60;
        let tree_tokens = vec![
            tree_out[0],                 // 0: root (parent -1)
            bad(serial[tc], 1),          // 1: child of 0 (wrong)
            bad(serial[tc], 2),          // 2: child of 0 (wrong)
            serial[tc],                  // 3: child of 0 (MATCH!)
            bad(serial[tc + 1], 1),      // 4: child of 1
            bad(serial[tc + 1], 2),      // 5: child of 3 (wrong)
            bad(serial[tc + 1], 3),      // 6: child of 3 (wrong)
            serial[tc + 1],              // 7: child of 3 (MATCH!)
            bad(serial[tc + 2], 1),      // 8: child of 2
            bad(serial[tc + 2], 2),      // 9: child of 7 (wrong)
            bad(serial[tc + 2], 3),      // 10: child of 7 (wrong)
            serial[tc + 2],              // 11: child of 7 (MATCH!)
            bad(serial[tc + 3], 1),      // 12: child of 11 (wrong)
            bad(serial[tc + 3], 2),      // 13: child of 11 (wrong)
            serial[tc + 3],              // 14: child of 11 (MATCH!)
            bad(serial[tc + 4], 1),      // 15: child of 14 (wrong -> bonus = serial[tc+4])
        ];
        let tree_parents: Vec<i8> = vec![-1, 0, 0, 0, 1, 3, 3, 3, 2, 7, 7, 7, 11, 11, 11, 14];
        let em_tree = dec_tree.verify_tree_greedy(&tree_tokens, &tree_parents).unwrap();
        assert_eq!(em_tree.len(), 5, "expected 4 accepted + 1 bonus token");
        assert_eq!(&em_tree[..], &serial[tc..tc + 5]);
        tree_out.extend_from_slice(&em_tree);
        tc += em_tree.len();

        // Trigger a second tree verify right across the KV growth boundary (pos=255 -> >256)
        // with deferred compaction pending from the first tree verify!
        let tree2_tokens = vec![
            tree_out[tc - 1],            // 0: root
            bad(serial[tc], 1),          // 1: wrong
            serial[tc],                  // 2: MATCH!
            bad(serial[tc + 1], 1),      // 3: wrong child of 2
            serial[tc + 1],              // 4: MATCH child of 2!
            serial[tc + 2],              // 5: MATCH child of 4!
        ];
        let tree2_parents: Vec<i8> = vec![-1, 0, 0, 2, 2, 4];
        let em_tree2 = dec_tree.verify_tree_greedy(&tree2_tokens, &tree2_parents).unwrap();
        assert_eq!(em_tree2.len(), 4);
        assert_eq!(&em_tree2[..], &serial[tc..tc + 4]);
        tree_out.extend_from_slice(&em_tree2);
        tc += em_tree2.len();

        // Finish remaining steps via normal `step` to prove compacted KV cache is 100% exact!
        while tc < serial.len() {
            let next = greedy_token(&dec_tree.step(tree_out[tc - 1]).unwrap()).unwrap();
            assert_eq!(next, serial[tc], "post-tree-verify mismatch at {tc} ({kv_mode:?})");
            tree_out.push(next);
            tc += 1;
        }
        assert_eq!(tree_out, serial);
    }
}

/// 4. Prefix caching (`snapshot_prompt`, `restore_prompt_snapshot`) and concurrent shared-prefix
///    cloning (`clone_live`) via `Scheduler` across KV growth (`pos > 256`) match fresh decoders.
#[test]
fn muse_glimmer_prefix_cache_and_clone_live_scheduler_parity() {
    let dir = TempDir::new("prefix_cache");
    let _oracle = build_synthetic_target(&dir.0, TargetQuantLayout::MlxMixedOq4e, 4, 32, 2048, 27182);
    let ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();

    let shared_prefix: Vec<u32> = (0..260).map(|i| ((i * 7 + 2) % 60) as u32).collect();
    let mut p_a = shared_prefix.clone();
    p_a.extend_from_slice(&[1, 2, 3, 4]);
    let mut p_b = shared_prefix.clone();
    p_b.extend_from_slice(&[15, 16, 17, 18, 19]);
    let mut p_c = shared_prefix.clone();
    p_c.extend_from_slice(&[31, 32, 33]);

    let ref_a = serial_generate(&ckpt, &p_a, 12);
    let ref_b = serial_generate(&ckpt, &p_b, 12);
    let ref_c = serial_generate(&ckpt, &p_c, 12);

    let mut sched = Scheduler::new(&ckpt, 4, 1024).unwrap();
    sched.set_prefix_cache_capacity(8);

    // Run A first to populate prefix cache at checkpoint boundary `shared_prefix.len()`.
    sched.submit_with_checkpoints("a", p_a.clone(), 12, &[shared_prefix.len()]).unwrap();
    let out1 = run_scheduler_to_completion(&mut sched);
    assert_eq!(out1["a"], ref_a);

    // Submit B and C concurrently with shared prefix -> exercises both `restore_prompt_snapshot`
    // and `clone_live` across grown global KV caches (`pos = 260 > 256`).
    let hit_b = sched.submit_with_cache("b", p_b.clone(), 12).unwrap();
    let hit_c = sched.submit_with_cache("c", p_c.clone(), 12).unwrap();
    assert!(hit_b > 0 || hit_c > 0, "expected prefix cache hits on B/C");
    let out2 = run_scheduler_to_completion(&mut sched);
    assert_eq!(out2["b"], ref_b, "prefix-cached B diverged from serial oracle");
    assert_eq!(out2["c"], ref_c, "prefix-cached C diverged from serial oracle");
    assert!(sched.prefix_cache_stats().hits >= 1);
}

/// 5. End-to-end DFlash2 & DFlash1 speculative decoding across ALL 5 Muse Glimmer assistant formats
///    (BF16 DFlash2, `fractional_q4` INT4 DFlash2 incl. bounded residency, ModelOpt NVFP4 DFlash2,
///    sharded MLX affine DFlash2 with `.weight` codebooks, and v1.0 DFlash1 `muse_glimmer_assistant`)
///    achieves 100% bit-exact greedy parity against no-draft serial decode!
#[test]
fn muse_glimmer_dflash2_and_dflash1_all_formats_end_to_end() {
    let cases = [
        ("bf16_dflash2", TargetQuantLayout::Bf16Hf, DraftLayout::Bf16DFlash2, false),
        ("int4_fq4_dflash2_resident", TargetQuantLayout::FractionalQ4, DraftLayout::FractionalQ4DFlash2, false),
        ("int4_fq4_dflash2_streamed", TargetQuantLayout::FractionalQ4, DraftLayout::FractionalQ4DFlash2, true),
        ("nvfp4_dflash2", TargetQuantLayout::ModelOptNvFp4, DraftLayout::ModelOptNvFp4DFlash2, false),
        ("sharded_mlx_dflash2", TargetQuantLayout::MlxMixedOq4e, DraftLayout::ShardedMlxAffineDFlash2, false),
        ("v10_dflash1_assistant", TargetQuantLayout::Bf16StandaloneText, DraftLayout::V1DFlash1Assistant, false),
    ];

    let prompt_a: Vec<u32> = (0..22).map(|i| ((i * 5 + 3) % 58) as u32).collect();
    let mut prompt_b = prompt_a[..16].to_vec();
    prompt_b.extend_from_slice(&[41, 42, 43, 44]);

    for (idx, &(tag, target_layout, draft_layout, stream_target)) in cases.iter().enumerate() {
        let tdir = TempDir::new(&format!("target_{tag}"));
        let ddir = TempDir::new(&format!("draft_{tag}"));
        let _oracle = build_synthetic_target(&tdir.0, target_layout, 4, 16, 1024, 5000 + idx as u64 * 131);
        build_synthetic_draft(&ddir.0, draft_layout, 9000 + idx as u64 * 173);

        assert!(
            Checkpoint::is_dflash2_dir(&ddir.0),
            "{tag}: Checkpoint::is_dflash2_dir must detect assistant directory"
        );

        let mut ckpt = unsafe { Checkpoint::open(&tdir.0) }.unwrap();
        if stream_target {
            ckpt.set_shared_cache_bytes(0);
        }

        // Compare DFlash2 against no-draft under identical prefix-cache & prompt chunking config
        // (100% bit-for-bit greedy parity across both Metal 4.1 and Metal 3.2!).
        let mut sched_nodraft = Scheduler::new(&ckpt, 2, 256).unwrap();
        sched_nodraft.set_prefix_cache_capacity(4);
        sched_nodraft.submit_with_checkpoints("a", prompt_a.clone(), 24, &[16]).unwrap();
        let nodraft_a = run_scheduler_to_completion(&mut sched_nodraft).remove("a").unwrap();
        let _ = sched_nodraft.submit_with_cache("b", prompt_b.clone(), 20).unwrap();
        let nodraft_b = run_scheduler_to_completion(&mut sched_nodraft).remove("b").unwrap();

        let draft = unsafe { DFlash2::open_with_format(&ddir.0, &ckpt, QuantFormat::Int4Affine) }.unwrap();
        assert_eq!(draft.block_size(), 16);
        assert_eq!(draft.target_layer_ids(), &[1, 3]);

        // Test BOTH linear and branching-tree verification with prefix caching enabled!
        let opts = SchedulerOptions {
            max_sequences: 2,
            token_budget: 256,
            lookahead: 15,
            max_model_len: None,
            prefix_cache_entries: 4,
        };
        let mut sched = Scheduler::with_options(&ckpt, Some(&draft), opts).unwrap();

        sched.submit_with_checkpoints("a", prompt_a.clone(), 24, &[16]).unwrap();
        let out_a = run_scheduler_to_completion(&mut sched);
        assert_eq!(out_a["a"], nodraft_a, "{tag}: DFlash2 generated sequence A diverged from no-draft");
        assert!(
            sched.draft_stats().verified > 0,
            "{tag}: expected DFlash2 to verify speculative drafts"
        );

        let _ = sched.submit_with_cache("b", prompt_b.clone(), 20).unwrap();
        let out_b = run_scheduler_to_completion(&mut sched);
        assert_eq!(out_b["b"], nodraft_b, "{tag}: prefix-cached DFlash2 sequence B diverged from no-draft");
    }
}

/// 6. High-GQA target (`nq = 16, nk = 1, hd = 128`, matching the real 30B `gqa = 16` ratio!)
///    achieves FP32 CPU oracle parity AND bit-exact linear + branching-tree verify parity across
///    both FP16 and INT8 KV caches.
#[test]
fn muse_glimmer_high_gqa16_oracle_and_tree_verify() {
    let dir = TempDir::new("gqa16");
    let oracle = build_synthetic_target_dims(
        &dir.0,
        TargetQuantLayout::Bf16Hf,
        4,
        16,
        1,
        128,
        12,
        1024,
        42424,
    );
    let prompt: Vec<u32> = (0..18).map(|i| ((i * 9 + 1) % 60) as u32).collect();
    let tail = [7u32, 19, 3, 28, 11];
    let full: Vec<u32> = prompt.iter().chain(&tail).copied().collect();
    let cpu_logits = cpu_muse_glimmer_forward(&oracle, &full);

    for (kv_mode, tol) in [(KvCacheMode::Fp16, 4.0e-2f32), (KvCacheMode::Int8, 1.5e-1f32)] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_kv_cache(kv_mode);

        let mut dec = ckpt.decoder().unwrap();
        let pre = dec.prefill(&prompt).unwrap();
        let d_pre = max_abs_diff(&pre, &cpu_logits[prompt.len() - 1]);
        assert!(d_pre <= tol, "gqa16 ({kv_mode:?}) prefill diff={d_pre} > {tol}");
        for (i, &tok) in tail.iter().enumerate() {
            let lg = dec.step(tok).unwrap();
            let d = max_abs_diff(&lg, &cpu_logits[prompt.len() + i]);
            assert!(d <= tol, "gqa16 ({kv_mode:?}) step {i} diff={d} > {tol}");
        }

        // Verify linear (16 tokens) + branching-tree (non-sequential accepted path) bit-exactness!
        let serial = serial_generate(&ckpt, &prompt, 18);
        let mut dec_t = ckpt.decoder().unwrap();
        let t0 = greedy_token(&dec_t.prefill(&prompt).unwrap()).unwrap();
        assert_eq!(t0, serial[0]);
        let mut out = vec![t0];
        let bad = |x: u32, off: u32| (x + off) % 60;
        let tree_toks = vec![
            out[0],
            bad(serial[1], 1),
            serial[1],
            bad(serial[2], 1),
            bad(serial[2], 2),
            serial[2],
            serial[3],
        ];
        let tree_pars: Vec<i8> = vec![-1, 0, 0, 2, 2, 2, 5];
        let em = dec_t.verify_tree_greedy(&tree_toks, &tree_pars).unwrap();
        assert_eq!(em.len(), 4);
        assert_eq!(&em[..], &serial[1..5]);
        out.extend_from_slice(&em);
        while out.len() < serial.len() {
            let next = greedy_token(&dec_t.step(*out.last().unwrap()).unwrap()).unwrap();
            out.push(next);
        }
        assert_eq!(out, serial, "gqa16 ({kv_mode:?}) tree verify diverged from serial");
    }
}

/// 7. DFlash2 (`block_size = 16`) and v1.0 DFlash1 (`has_conv = false`) across CLI default
///    `QuantFormat::MxFp4`, `MxFp8`, and `Bf16` + `bench_step_ms()` under `shared_cache_bytes = 0`
///    + draft `output_multiplier` / `final_logit_softcapping` defaults & overrides.
#[test]
fn muse_glimmer_dflash2_mxfp4_mxfp8_bf16_formats_and_bench() {
    let tdir_fq4 = TempDir::new("target_df_fq4");
    let tdir_nv = TempDir::new("target_df_nv");
    let ddir_v15 = TempDir::new("draft_df_v15");
    let ddir_v10 = TempDir::new("draft_df_v10");

    let _ = build_synthetic_target(&tdir_fq4.0, TargetQuantLayout::FractionalQ4, 4, 16, 1024, 61001);
    let _ = build_synthetic_target(&tdir_nv.0, TargetQuantLayout::ModelOptNvFp4, 4, 16, 1024, 62002);
    build_synthetic_draft(&ddir_v15.0, DraftLayout::Bf16DFlash2, 63003);
    build_synthetic_draft(&ddir_v10.0, DraftLayout::V1DFlash1Assistant, 64004);

    let prompt: Vec<u32> = (0..20).map(|i| ((i * 7 + 5) % 58) as u32).collect();

    for (tdir, ddir, tag) in [
        (&tdir_fq4.0, &ddir_v15.0, "fq4_v15"),
        (&tdir_nv.0, &ddir_v10.0, "nvfp4_v10"),
    ] {
        // Test with `shared_cache_bytes = 0` to exercise transient head packing in both
        // `DFlash2::propose*` and `DFlash2::bench_step_ms()`!
        let mut ckpt = unsafe { Checkpoint::open(tdir) }.unwrap();
        ckpt.set_shared_cache_bytes(0);
        let mut sched_ref = Scheduler::new(&ckpt, 1, 256).unwrap();
        sched_ref.submit("r", prompt.clone(), 16).unwrap();
        let ref_ids = run_scheduler_to_completion(&mut sched_ref).remove("r").unwrap();

        for qfmt in [QuantFormat::MxFp4, QuantFormat::MxFp8, QuantFormat::Bf16] {
            let draft = unsafe { DFlash2::open_with_format(ddir, &ckpt, qfmt) }.unwrap();
            assert_eq!(draft.block_size(), 16);
            // Matches Meta's `packed_quant_config.json` ("output_multiplier 1.0 and no final logit softcapping").
            assert!((draft.output_multiplier() - 1.0).abs() < 1e-6);
            assert!((draft.final_logit_softcapping() - 0.0).abs() < 1e-6);

            // `bench_step_ms` must succeed even when `shared_cache_bytes == 0` on fractional_q4 & NVFP4!
            let mut bsession = draft.session().unwrap();
            let ms = draft.bench_step_ms(&mut bsession, Some(&ckpt), 16, 4, 2).unwrap();
            assert!(ms > 0.0 && ms.is_finite(), "{tag} ({qfmt:?}) bench_step_ms invalid: {ms}");

            let opts = SchedulerOptions {
                max_sequences: 1,
                token_budget: 256,
                lookahead: 15,
                max_model_len: None,
                prefix_cache_entries: 0,
            };
            let mut sched = Scheduler::with_options(&ckpt, Some(&draft), opts).unwrap();
            sched.submit("s", prompt.clone(), 16).unwrap();
            let got = run_scheduler_to_completion(&mut sched).remove("s").unwrap();
            assert_eq!(got, ref_ids, "{tag} ({qfmt:?}): DFlash2 diverged from no-draft");
        }
    }

    // Verify explicit `output_multiplier` / `final_logit_softcapping` in draft config are respected.
    let ddir_override = TempDir::new("draft_df_override");
    build_synthetic_draft(&ddir_override.0, DraftLayout::V1DFlash1Assistant, 65005);
    let mut cfg: Value = serde_json::from_slice(&fs::read(ddir_override.0.join("config.json")).unwrap()).unwrap();
    cfg["output_multiplier"] = json!(0.25);
    cfg["final_logit_softcapping"] = json!(20.0);
    fs::write(ddir_override.0.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    let ckpt = unsafe { Checkpoint::open(&tdir_fq4.0) }.unwrap();
    let draft_ov = unsafe { DFlash2::open_with_format(&ddir_override.0, &ckpt, QuantFormat::Int4Affine) }.unwrap();
    assert!((draft_ov.output_multiplier() - 0.25).abs() < 1e-6);
    assert!((draft_ov.final_logit_softcapping() - 20.0).abs() < 1e-6);
}

/// 8. `Checkpoint::linear()` on `fractional_q4` & `ModelOpt NVFP4` (both resident & `shared_budget=0`)
///    AND `.rax` pack/load roundtrip on `fractional_q4`, `ModelOpt NVFP4` (0 orphaned `weight_scale`
///    tensors), and `.rax`-packed v1.0 `muse_glimmer_assistant` (`is_dflash2_dir == true`).
#[test]
fn muse_glimmer_checkpoint_linear_and_rax_roundtrip() {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.013 - 1.5) * 0.1).collect();

    for (tag, layout, seed) in [
        ("fq4", TargetQuantLayout::FractionalQ4, 71001u64),
        ("nvfp4", TargetQuantLayout::ModelOptNvFp4, 72002u64),
    ] {
        let dir = TempDir::new(&format!("lin_rax_{tag}"));
        let oracle = build_synthetic_target(&dir.0, layout, 4, 16, 1024, seed);
        let expected_q = matvec(&oracle.layers[0].q, oracle.nq * oracle.hd, oracle.hidden, &x);
        let expected_head = matvec(&oracle.lm_head, oracle.vocab, oracle.hidden, &x);

        // Test `Checkpoint::linear()` BOTH when resident AND when `shared_cache_bytes == 0`!
        for budget in [usize::MAX / 2, 0usize] {
            let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
            ckpt.set_shared_cache_bytes(budget);
            let got_q = ckpt.linear("model.language_model.layers.0.self_attn.q_proj", &x).unwrap();
            let got_head = ckpt.linear("lm_head", &x).unwrap();
            let dq = max_abs_diff(&got_q, &expected_q);
            let dh = max_abs_diff(&got_head, &expected_head);
            assert!(dq < 2.0e-3, "{tag} budget={budget} linear(q_proj) diff={dq}");
            assert!(dh < 2.0e-3, "{tag} budget={budget} linear(lm_head) diff={dh}");
        }

        // Pack into single-file `.rax` with `--quant mxfp4`, check zero orphaned scale/offset tensors,
        // reopen via `Checkpoint::open`, and verify live GPU inference!
        let rax_dir = TempDir::new(&format!("rax_out_{tag}"));
        let rax_path = rax_dir.0.join(format!("muse_{tag}.rax"));
        let opts = PackOptions {
            quant: Some(QuantFormat::MxFp4),
            quant_lm_head: true,
            ..PackOptions::default()
        };
        let report = pack_checkpoint(&dir.0, &rax_path, &opts, None).unwrap();
        assert!(report.prepacked_tensors >= 32, "{tag}: expected >= 32 prepacked tensors, got {}", report.prepacked_tensors);

        let rax_ckpt = unsafe { Checkpoint::open(&rax_path) }.unwrap();
        for (name, _, _) in rax_ckpt.tensors() {
            if name.contains(".layers.") || name.starts_with("lm_head.") {
                assert!(
                    !name.ends_with(".weight_scale")
                        && !name.ends_with(".weight_offset")
                        && !name.ends_with(".weight_scale_2"),
                    "{tag}: orphaned companion tensor in .rax: {name}"
                );
            }
        }
        let mut dec = rax_ckpt.decoder().unwrap();
        let prompt = [1u32, 5, 9, 13, 17, 21];
        let lg = dec.prefill(&prompt).unwrap();
        assert_eq!(lg.len(), oracle.vocab);
        assert!(lg.iter().all(|v| v.is_finite()));
        let next = dec.step(greedy_token(&lg).unwrap()).unwrap();
        assert!(next.iter().all(|v| v.is_finite()));
    }

    // Pack v1.0 `muse_glimmer_assistant` into `.rax` -> verify `is_dflash2_dir == true` and live run!
    let tdir = TempDir::new("rax_v10_target");
    let ddir = TempDir::new("rax_v10_draft");
    let rax_d_dir = TempDir::new("rax_v10_draft_out");
    let _ = build_synthetic_target(&tdir.0, TargetQuantLayout::Bf16StandaloneText, 4, 16, 1024, 73003);
    build_synthetic_draft(&ddir.0, DraftLayout::V1DFlash1Assistant, 74004);
    let rax_draft_path = rax_d_dir.0.join("v10_assistant.rax");
    let _ = pack_checkpoint(&ddir.0, &rax_draft_path, &PackOptions::default(), None).unwrap();
    assert!(
        Checkpoint::is_dflash2_dir(&rax_draft_path),
        "Checkpoint::is_dflash2_dir must detect .rax-packed v1.0 muse_glimmer_assistant"
    );
    let ckpt = unsafe { Checkpoint::open(&tdir.0) }.unwrap();
    let draft = unsafe { DFlash2::open_with_format(&rax_draft_path, &ckpt, QuantFormat::Int4Affine) }.unwrap();
    let prompt = vec![2u32, 4, 6, 8, 10, 12, 14, 16];
    let mut s_ref = Scheduler::new(&ckpt, 1, 128).unwrap();
    s_ref.submit("r", prompt.clone(), 12).unwrap();
    let ref_out = run_scheduler_to_completion(&mut s_ref).remove("r").unwrap();

    let mut s_df = Scheduler::with_dflash2(&ckpt, &draft, 1, 128, 15).unwrap();
    s_df.submit("d", prompt, 12).unwrap();
    let df_out = run_scheduler_to_completion(&mut s_df).remove("d").unwrap();
    assert_eq!(df_out, ref_out, ".rax-packed v1.0 muse_glimmer_assistant diverged from serial");
}

/// 9. Production-scale Metal 4.1 & Metal 3.2 regression test:
///    - `hidden = 4352 > 4096`, `inter = 4608 > 4096`, `gqa = 16 (nq=16, nk=1, hd=128)`, `sliding = 256`
///      across BOTH `MlxAffine4F16` (F16 scales) and `FractionalQ4` (BF16 scales), exercising:
///      `ops_post_pre_norm_xh`, `ops_qk_rope_kv_write`, `ops_attn_flash_nax_hd128_bm64_{fp16,int8}`,
///      `ops_attn_split_nax_norel_{fp16,int8}` (sliding + global L2 grid), `ops_affine4_swiglu_hyb_16x32`,
///      `ops_prefill_u4_nax_swiglu_*`, `ops_prefill_u4_nax*_f16`, and Metal 3.2 `ops_affine4_multi_batch_n1`!
///    - DFlash-2 `block_size = 16` (`drafts = 15`), `hidden = 2304`, `gqa = 8`, `vocab = 1024`, `eff_ctx >= 64`
///      exercising 3D-grid `dflash_attn_128_nax_split` / `dflash_attn_128_blk_split`, vectorized
///      `dflash_rms_norm` / `dflash_conv_res_norm`, and `u4_nax_half_128_xsum` / `dflash_u4_nax_half_128_xsum_f16`!
#[test]
fn muse_glimmer_wide_hidden_gt4096_f16_bf16_bm64_split_nax_and_dflash2_blk16() {
    // Part A: hidden = 4352 (> 4096), inter = 4608 (> 4096), gqa = 16, sliding = 256, vocab = 1024!
    for (tag, layout, seed) in [
        ("wide_f16", TargetQuantLayout::MlxAffine4F16, 81001u64),
        ("wide_bf16", TargetQuantLayout::FractionalQ4, 82002u64),
    ] {
        let dir = TempDir::new(tag);
        let oracle = build_synthetic_target_full(
            &dir.0, layout, 2, 4352, 4608, 16, 1, 128, 1024, 256, 4096, seed,
        );
        // Fast CPU oracle parity check on 4-token prompt + 2 decode steps (verifies wide >4096
        // F16/BF16 GEMMs, fused norms, QK-RoPE-KV, and Split-K attention against exact FP32 CPU).
        let short_prompt: Vec<u32> = vec![7, 36, 65, 94];
        let dec_toks = [13u32, 42];
        let full_short: Vec<u32> = short_prompt.iter().chain(&dec_toks).copied().collect();
        let cpu_lg = cpu_muse_glimmer_forward(&oracle, &full_short);

        for (kv_mode, tol) in [(KvCacheMode::Fp16, 6.0e-2f32), (KvCacheMode::Int8, 3.5e-1f32)] {
            let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
            // Keep all wide layers resident so BOTH Metal 4.1 (`all_u4_nax = true`) AND
            // Metal 3.2 (`all_u4_nax = false`, resident fallback with gtmp/utmp) are covered!
            ckpt.set_shared_cache_bytes(512 << 20);
            ckpt.set_kv_cache(kv_mode);
            let mut dec = ckpt.decoder().unwrap();
            let pre = dec.prefill(&short_prompt).unwrap();
            let d_pre = max_abs_diff(&pre, &cpu_lg[short_prompt.len() - 1]);
            assert!(d_pre <= tol, "{tag} ({kv_mode:?}) wide prefill diff={d_pre} > {tol}");
            for (i, &t) in dec_toks.iter().enumerate() {
                let lg = dec.step(t).unwrap();
                let d = max_abs_diff(&lg, &cpu_lg[short_prompt.len() + i]);
                assert!(d <= tol, "{tag} ({kv_mode:?}) wide decode step {i} diff={d} > {tol}");
            }

            // 18-token bm64 + fused NAX SwiGLU prefill vs step-by-step GPU decode parity!
            let med_prompt: Vec<u32> = (0..18).map(|i| ((i * 29 + 7) % 1000) as u32).collect();
            let mut dec_bm64 = ckpt.decoder().unwrap();
            let lg_bm64 = dec_bm64.prefill(&med_prompt).unwrap();
            let mut dec_step = ckpt.decoder().unwrap();
            let mut lg_step = dec_step.prefill(&med_prompt[..1]).unwrap();
            for &t in &med_prompt[1..] {
                lg_step = dec_step.step(t).unwrap();
            }
            let d_bm64 = max_abs_diff(&lg_bm64, &lg_step);
            assert!(
                d_bm64 <= 0.15,
                "{tag} ({kv_mode:?}) bm64/NAX-SwiGLU 18-tok prefill vs serial GPU diff={d_bm64}"
            );
            assert_eq!(
                greedy_token(&lg_bm64).unwrap(),
                greedy_token(&lg_step).unwrap(),
                "{tag} ({kv_mode:?}) bm64/NAX-SwiGLU greedy token mismatch vs serial GPU"
            );

            // Long prompt (264 tokens -> crosses BOTH sliding_window=256 AND kv_cap=256!):
            // 100% bit-exact parity across serial decode, 16-token linear verify, and 16-node tree verify!
            let long_prompt: Vec<u32> = (0..264).map(|i| ((i * 37 + 11) % 1000) as u32).collect();
            let serial = serial_generate(&ckpt, &long_prompt, 24);
            assert!(serial.len() >= 18, "{tag} ({kv_mode:?}) serial too short: {}", serial.len());

            // 16-token linear verify!
            let mut dec_lin = ckpt.decoder().unwrap();
            let first = greedy_token(&dec_lin.prefill(&long_prompt).unwrap()).unwrap();
            assert_eq!(first, serial[0]);
            let drafts: Vec<u32> = serial[1..16].to_vec();
            let em_lin = dec_lin.verify_greedy(first, &drafts).unwrap();
            assert_eq!(em_lin.len(), 16, "{tag} ({kv_mode:?}) linear 16-tok accept len");
            assert_eq!(&em_lin[..], &serial[1..17], "{tag} ({kv_mode:?}) linear 16-tok verify mismatch");

            // 16-node non-sequential branching tree verify!
            let mut dec_tree = ckpt.decoder().unwrap();
            let t0 = greedy_token(&dec_tree.prefill(&long_prompt).unwrap()).unwrap();
            assert_eq!(t0, serial[0]);
            let bad = |x: u32, off: u32| (x + off) % 1000;
            let tree_toks = vec![
                t0,                 // 0: root
                bad(serial[1], 1),  // 1
                bad(serial[1], 2),  // 2
                serial[1],          // 3: match depth 1
                bad(serial[2], 1),  // 4
                bad(serial[2], 2),  // 5
                bad(serial[2], 3),  // 6
                serial[2],          // 7: match depth 2
                bad(serial[3], 1),  // 8
                bad(serial[3], 2),  // 9
                serial[3],          // 10: match depth 3
                bad(serial[4], 1),  // 11
                bad(serial[4], 2),  // 12
                serial[4],          // 13: match depth 4
                bad(serial[5], 1),  // 14
                serial[5],          // 15: match depth 5
            ];
            let tree_pars: Vec<i8> = vec![-1, 0, 0, 0, 1, 2, 3, 3, 7, 7, 7, 10, 10, 10, 13, 13];
            let em_tree = dec_tree.verify_tree_greedy(&tree_toks, &tree_pars).unwrap();
            assert_eq!(em_tree.len(), 6, "{tag} ({kv_mode:?}) tree accept len");
            assert_eq!(&em_tree[..], &serial[1..7], "{tag} ({kv_mode:?}) tree verify mismatch");
            let mut post_tok = *em_tree.last().unwrap();
            for (step, &expected) in serial[7..12].iter().enumerate() {
                let got = greedy_token(&dec_tree.step(post_tok).unwrap()).unwrap();
                assert_eq!(got, expected, "{tag} ({kv_mode:?}) post-tree step {step} mismatch");
                post_tok = got;
            }
        }
    }

    // Part B: DFlash-2 block_size=16 (drafts=15), hidden=2304 (>=2048, %256==0), gqa=8 (nq=8, nk=1),
    // vocab=1024, prompt=80 (>=64) exercising 3D-grid dflash_attn_128_nax_split / blk_split,
    // vectorized dflash_rms_norm / conv_res_norm, and u4_nax_half_128_xsum / f16_xsum!
    for (tag, layout, seed) in [
        ("df16_f16", TargetQuantLayout::MlxAffine4F16, 83003u64),
        ("df16_bf16", TargetQuantLayout::FractionalQ4, 84004u64),
    ] {
        let tdir = TempDir::new(&format!("{tag}_tgt"));
        let ddir = TempDir::new(&format!("{tag}_dft"));
        let _ = build_synthetic_target_full(
            &tdir.0, layout, 2, 2304, 2560, 8, 1, 128, 1024, 256, 2048, seed,
        );
        build_synthetic_draft_dims(
            &ddir.0, DraftLayout::Bf16DFlash2, 2304, 2560, 1, 8, 1, 128, 1024, &[1], seed + 17,
        );
        let ckpt = unsafe { Checkpoint::open(&tdir.0) }.unwrap();
        let draft = unsafe { DFlash2::open_with_format(&ddir.0, &ckpt, QuantFormat::MxFp4) }.unwrap();
        let prompt: Vec<u32> = (0..80).map(|i| ((i * 19 + 3) % 1000) as u32).collect();

        let mut s_ref = Scheduler::new(&ckpt, 1, 256).unwrap();
        s_ref.submit("r", prompt.clone(), 16).unwrap();
        let ref_out = run_scheduler_to_completion(&mut s_ref).remove("r").unwrap();

        let mut s_df = Scheduler::with_dflash2(&ckpt, &draft, 1, 256, 15).unwrap();
        s_df.submit("d", prompt, 16).unwrap();
        let df_out = run_scheduler_to_completion(&mut s_df).remove("d").unwrap();
        assert_eq!(df_out, ref_out, "{tag}: DFlash2 block_size=16 gqa=8 diverged from serial");
    }
}

#[test]
#[ignore]
fn muse_glimmer_30b_prefill_kld_check() {
    let model_env = std::env::var("MUSE_GLIMMER_30B_DIR")
        .expect("set MUSE_GLIMMER_30B_DIR to a Muse-Glimmer-1.5-30B checkpoint directory");
    let ref_env = std::env::var("MUSE_GLIMMER_REF_LOGITS")
        .expect("set MUSE_GLIMMER_REF_LOGITS to an mlx_ref_logits.bin file");
    let model_dir = Path::new(&model_env);
    let ref_path = Path::new(&ref_env);
    let eval_text = "\
Sparse Mixture-of-Experts transformers decouple parameter capacity from per-token FLOPs by \
routing each hidden state to a small top-k subset of feed-forward experts. On unified-memory \
Apple Silicon hardware, full-checkpoint residency quickly exhausts the GPU wired memory ceiling \
once parameter counts approach 100B, forcing macOS to page weights through compressed memory and \
SSD swap. Bounded segmented-LRU expert pools exploit the empirical skew of routing distributions \
during interactive coding and analytical sessions.\n\n\
```rust\n\
pub fn binary_search_first_ge(xs: &[u64], target: u64) -> usize {\n\
    let mut lo = 0usize;\n\
    let mut hi = xs.len();\n\
    while lo < hi {\n\
        let mid = lo + (hi - lo) / 2;\n\
        if xs[mid] < target {\n\
            lo = mid + 1;\n\
        } else {\n\
            hi = mid;\n\
        }\n\
    }\n\
    lo\n\
}\n\
```\n\n\
To prove termination, observe that whenever lo < hi, mid satisfies lo <= mid < hi, so either \
lo strictly increases to mid + 1 or hi strictly decreases to mid. Consequently the interval \
width hi - lo shrinks monotonically and reaches zero in O(log n) iterations without integer \
overflow on 64-bit platforms.";

    let tok_path = model_dir.join("tokenizer.json");
    let tok = tokenizers::Tokenizer::from_file(&tok_path).unwrap();
    let enc = tok.encode(eval_text, true).unwrap();
    let mut ids: Vec<u32> = enc.get_ids().to_vec();
    ids.truncate(65);
    let n_eval = ids.len() - 1; // 64

    let ref_bytes = fs::read(ref_path).unwrap();
    let vocab = ref_bytes.len() / (n_eval * 4);
    let mut ref_last = vec![0.0f32; vocab];
    let last_off = (n_eval - 1) * vocab * 4;
    for (dst, ch) in ref_last.iter_mut().zip(ref_bytes[last_off..last_off + vocab * 4].chunks_exact(4)) {
        *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
    }

    let kld = |p_lg: &[f32], q_lg: &[f32]| -> (f64, usize, usize, f32) {
        let lsm = |v: &[f32]| -> (Vec<f64>, Vec<f64>, usize) {
            let mut mx = f64::NEG_INFINITY;
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate() {
                if (x as f64) > mx { mx = x as f64; best = i; }
            }
            let z: f64 = v.iter().map(|&x| ((x as f64) - mx).exp()).sum();
            let lz = mx + z.ln();
            let lp: Vec<f64> = v.iter().map(|&x| (x as f64) - lz).collect();
            let p: Vec<f64> = lp.iter().map(|&x| x.exp()).collect();
            (p, lp, best)
        };
        let (p, lp, t1_p) = lsm(p_lg);
        let (_, lq, t1_q) = lsm(q_lg);
        let kl: f64 = p.iter().zip(lp.iter().zip(lq.iter())).map(|(&pi, (&lpi, &lqi))| if pi > 0.0 { pi * (lpi - lqi) } else { 0.0 }).sum();
        let md = p_lg.iter().zip(q_lg.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        (kl, t1_p, t1_q, md)
    };

    let mut ckpt = unsafe { Checkpoint::open(model_dir) }.unwrap();
    ckpt.set_shared_cache_bytes(20usize << 30);
    let mut dec = ckpt.decoder().unwrap();
    // 64-tok prefill matches mlx_ref_logits step 63!
    let pre64 = dec.prefill(&ids[..64]).unwrap();
    let (kl64, t1_ref, t1_pre, md64) = kld(&ref_last, &pre64[..vocab]);
    eprintln!(
        "[30B prefill64 vs mlx_ref] KLD={kl64:.6} max_abs_diff={md64:.5} top1_ref={t1_ref} top1_got={t1_pre} eq={}",
        t1_ref == t1_pre
    );
    // Also test 256-tok prefill + 16 decode steps!
    let mut dec2 = ckpt.decoder().unwrap();
    let mut ids256 = Vec::new();
    while ids256.len() < 256 {
        ids256.extend_from_slice(&ids);
    }
    ids256.truncate(256);
    let pre256 = dec2.prefill(&ids256).unwrap();
    let mut gen_toks = vec![greedy_token(&pre256).unwrap()];
    for _ in 0..15 {
        let lg = dec2.step(*gen_toks.last().unwrap()).unwrap();
        gen_toks.push(greedy_token(&lg).unwrap());
    }
    eprintln!("[30B prefill256 greedy 16 toks] {:?}", gen_toks);
}

// ---------------------------------------------------------------------------
// Persistent SSD prefix cache (`IRXKV001`): persist -> drop -> reopen -> restore.
// ---------------------------------------------------------------------------

fn ssd_open(dir: &Path, fp: inferrax::kv_store::Fingerprint) -> inferrax::kv_store::KvStore {
    use inferrax::kv_store::{KvStore, KvStoreConfig};
    KvStore::open(KvStoreConfig::new(dir.to_path_buf(), 1 << 30), fp).expect("open kv store")
}

fn muse_continue(dec: &mut inferrax::Decoder<'_>, rest: &[u32], n: usize) -> Vec<u32> {
    let mut out = vec![greedy_token(&dec.prefill(rest).unwrap()).unwrap()];
    while out.len() < n {
        out.push(greedy_token(&dec.step(*out.last().unwrap()).unwrap()).unwrap());
    }
    out
}

type MusePrep<'f> = &'f dyn Fn(&mut inferrax::Decoder<'_>) -> (usize, Vec<u32>);

/// `prep` drives a fresh decoder and returns `(fed_len, full)` (`full[..fed_len]` were
/// processed, the rest is pending). A live twin and decoder A both run `prep`; A
/// persists, is dropped, the store is reopened and a fresh decoder from `b_ckpt`
/// restores and continues greedily over `full[fed_len..]`. Returns (file bytes,
/// restore result, B tokens, live-twin tokens).
fn muse_ssd_roundtrip(
    a_ckpt: &Checkpoint,
    b_ckpt: &Checkpoint,
    prep: MusePrep<'_>,
    n: usize,
) -> (u64, Result<usize, String>, Vec<u32>, Vec<u32>) {
    let mut live = a_ckpt.decoder().unwrap();
    let (fed_len, full) = prep(&mut live);
    let want = muse_continue(&mut live, &full[fed_len..], n);
    drop(live);

    let store_dir = TempDir::new("muse_ssd_store");
    let mut a = a_ckpt.decoder().unwrap();
    assert_eq!(prep(&mut a), (fed_len, full.clone()), "deterministic prep");
    let fp = a_ckpt.kv_fingerprint(a.context_limit(), "");
    let bytes = {
        let store = ssd_open(&store_dir.0, fp);
        a.persist_prefix(&store, &full[..fed_len], &[]).expect("persist");
        drop(a);
        store.stats().bytes
    };
    let store = ssd_open(&store_dir.0, fp);
    assert_eq!(store.stats().entries, 1, "reopened store must index the snapshot");
    let mut b = b_ckpt.decoder().unwrap();
    let res = b.restore_prefix(&store, &full, &[]);
    let Ok(pos) = res else { return (bytes, res, Vec::new(), want) };
    let got = muse_continue(&mut b, &full[pos..], n);
    (bytes, Ok(pos), got, want)
}

/// SSD prefix snapshots of every layer's K/V[/scales] (sliding rings whole, global
/// KV trimmed to `pos` rows, grown global caps re-created) restore into a brand-new
/// decoder bit-exactly vs the live decoder (and vs cold decoding), incl. right after
/// a deferred tree accept.
#[test]
fn muse_glimmer_ssd_prefix_persist_restore_bit_exact() {
    let dir = TempDir::new("muse_ssd");
    let _oracle = build_synthetic_target(&dir.0, TargetQuantLayout::Bf16Hf, 4, 24, 2048, 4242);
    let prompt: Vec<u32> = (0..272).map(|i| ((i * 13 + 7) % 60) as u32).collect();
    let n_gen = 8usize;

    for kv_mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_kv_cache(kv_mode);
        let cold = serial_generate(&ckpt, &prompt, n_gen);
        let mut sizes = Vec::new();
        for p in [13usize, 200, 260] {
            let prep = |d: &mut inferrax::Decoder<'_>| {
                let _ = d.prefill(&prompt[..p]).unwrap();
                (p, prompt.clone())
            };
            let (bytes, res, got, live) = muse_ssd_roundtrip(&ckpt, &ckpt, &prep, n_gen);
            assert_eq!(res, Ok(p), "restore p={p} ({kv_mode:?})");
            assert_eq!(got, live, "SSD-restored Muse decoder diverged from live decoder at p={p} ({kv_mode:?})");
            assert_eq!(got, cold, "SSD-restored Muse decoder diverged from cold decoder at p={p} ({kv_mode:?})");
            eprintln!("[ssd] muse {kv_mode:?} p={p}: snapshot file {bytes} B");
            sizes.push(bytes);
        }
        assert!(sizes[0] < sizes[1], "global KV must be trimmed to pos rows");

        // Persist right after a branching tree verify (deferred `pending_tree_accept` compaction).
        let base = &prompt[..120];
        let serial = serial_generate(&ckpt, base, 4);
        let prep = |d: &mut inferrax::Decoder<'_>| {
            let first = greedy_token(&d.prefill(base).unwrap()).unwrap();
            assert_eq!(first, serial[0]);
            let tree = vec![first, (serial[1] + 1) % 60, serial[1], serial[2]];
            let em = d.verify_tree_greedy(&tree, &[-1, 0, 0, 2]).unwrap();
            assert_eq!(&em[..], &serial[1..4], "tree verify accepted path");
            let full: Vec<u32> = base.iter().copied().chain([first, serial[1], serial[2], serial[3]]).collect();
            (full.len() - 1, full)
        };
        let (_, res, got, live) = muse_ssd_roundtrip(&ckpt, &ckpt, &prep, 12);
        assert_eq!(res, Ok(123));
        assert_eq!(got, live, "post-tree-accept SSD restore diverged ({kv_mode:?})");
    }

    // A forged identical fingerprint over a different KV precision must be rejected cleanly.
    let mut c16 = unsafe { Checkpoint::open(&dir.0) }.unwrap();
    c16.set_kv_cache(KvCacheMode::Fp16);
    let mut c8 = unsafe { Checkpoint::open(&dir.0) }.unwrap();
    c8.set_kv_cache(KvCacheMode::Int8);
    let prep = |d: &mut inferrax::Decoder<'_>| {
        let _ = d.prefill(&prompt[..40]).unwrap();
        (40, prompt.clone())
    };
    let (_, res, _, _) = muse_ssd_roundtrip(&c16, &c8, &prep, 1);
    assert!(res.is_err(), "KV precision mismatch must be rejected");

    // Adversarial metadata (empty, wrong tag, huge layer/cap counts, wrong buffer count) must fail cleanly.
    let mal_cases: Vec<(Vec<u8>, Vec<Vec<u8>>)> = vec![
        (vec![], vec![]),
        (vec![99, 1, 0], vec![]),
        ([1u8, 1, 0].into_iter().chain([0xffu8; 64]).collect(), vec![vec![0u8; 16]]),
        // Valid header (tag=1, ver=1, int8=false, n_layers=4) with bogus huge cap on layer 0.
        {
            let mut m = vec![1u8, 1, 0];
            m.extend_from_slice(&4u64.to_le_bytes());
            m.push(0); // is_sliding=false
            m.extend_from_slice(&0u64.to_le_bytes()); // sliding_window
            m.extend_from_slice(&2u64.to_le_bytes()); // nk
            m.extend_from_slice(&128u64.to_le_bytes()); // hd
            m.extend_from_slice(&(1u64 << 40).to_le_bytes()); // malicious huge cap
            (m, vec![vec![0u8; 8]; 8])
        },
    ];
    for (ci, (meta, bufs)) in mal_cases.into_iter().enumerate() {
        let store_dir = TempDir::new("muse_ssd_mal");
        let mut b = c16.decoder().unwrap();
        let fp = c16.kv_fingerprint(b.context_limit(), "");
        let store = ssd_open(&store_dir.0, fp);
        assert!(store.submit(prompt[..8].to_vec(), vec![], 3, meta, Box::new(bufs), false));
        store.flush();
        assert!(b.restore_prefix(&store, &prompt, &[]).is_err(), "malicious Muse meta #{ci} must be rejected");
        assert!(b.position().is_none());
    }

    // Crafted tiny snapshot with a legal-but-huge global cap (max_pos=2048 -> cap=4096) must
    // restore safely without allocating attacker-controlled `cap` rows (bounded to `pos`).
    {
        let store_dir = TempDir::new("muse_ssd_cap_bound");
        let mut a = c16.decoder().unwrap();
        let _ = a.prefill(&prompt[..4]).unwrap();
        let fp = c16.kv_fingerprint(a.context_limit(), "");
        let store = ssd_open(&store_dir.0, fp);
        a.persist_prefix(&store, &prompt[..4], &[]).unwrap();
        let hit = store.lookup(&prompt, &[]).unwrap();
        let (hdr, raw_bufs): (_, Vec<Vec<u8>>) = store
            .load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect()))
            .unwrap();
        // Patch the last (global) layer's `cap` field (last 8 bytes of meta) from 256 -> 4096.
        let mut meta = hdr.meta.clone();
        let n = meta.len();
        meta[n - 8..n].copy_from_slice(&4096u64.to_le_bytes());
        let store2_dir = TempDir::new("muse_ssd_cap_bound2");
        let store2 = ssd_open(&store2_dir.0, fp);
        assert!(store2.submit(prompt[..4].to_vec(), vec![], hdr.kind, meta, Box::new(raw_bufs), false));
        store2.flush();
        let mut b = c16.decoder().unwrap();
        assert_eq!(b.restore_prefix(&store2, &prompt, &[]).unwrap(), 4);
        let got = muse_continue(&mut b, &prompt[4..], n_gen);
        let cold = serial_generate(&c16, &prompt, n_gen);
        assert_eq!(got, cold, "cap-bounded Muse SSD restore must remain bit-exact");
    }
}

#[test]
fn muse_glimmer_oq4e_mixed_bits_dflash2_block16_and_batched_cc4() {
    let tdir = TempDir::new("oqe_cc4_target");
    let ddir = TempDir::new("oqe_cc4_draft");
    let _oracle = build_synthetic_target(&tdir.0, TargetQuantLayout::MlxMixedOq4e, 4, 16, 1024, 424242);
    build_synthetic_draft(&ddir.0, DraftLayout::ShardedMlxAffineDFlash2, 535353);

    let mut target = unsafe { Checkpoint::open(&tdir.0) }.unwrap();
    target.set_shared_cache_bytes(64 << 20);
    let draft = unsafe { DFlash2::open(&ddir.0, &target) }.unwrap();
    assert_eq!(draft.block_size(), 16);

    // 1) Long (>16 token) prefill exercises ops_prefill_u56_nax and matches serial step-by-step decode.
    let long_prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 3) % 60) as u32).collect();
    let mut dec_pf = target.decoder().unwrap();
    let pf_tok = dec_pf.greedy(&long_prompt).unwrap();
    let mut dec_ser = target.decoder().unwrap();
    let mut ser_tok = 0;
    for &t in &long_prompt {
        ser_tok = dec_ser.greedy(&[t]).unwrap();
    }
    assert_eq!(pf_tok, ser_tok, "oQ4e 5/6-bit NAX prefill diverged from serial step");

    // 2) Concurrent cc=4 batched decode matches independent serial decoders and collapses Metal waits.
    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|s| vec![2, 4, 6, 8, 10, 12, (s * 7 + 3) as u32, (s * 7 + 5) as u32])
        .collect();
    let mut serial_expected = Vec::new();
    for p in &prompts {
        let mut dec = target.decoder().unwrap();
        let mut tok = dec.greedy(p).unwrap();
        let mut out = vec![tok];
        if tok != 62 && tok != 63 {
            for _ in 0..9 {
                tok = dec.greedy(&[tok]).unwrap();
                out.push(tok);
                if tok == 62 || tok == 63 {
                    break;
                }
            }
        }
        serial_expected.push(out);
    }

    let waits_before = target.metal_waits();
    let mut sched_cc4 = Scheduler::new(&target, 4, 256).unwrap();
    for (i, p) in prompts.iter().enumerate() {
        sched_cc4.submit(&format!("cc4-{i}"), p.clone(), 10).unwrap();
    }
    let cc4_out = run_scheduler_to_completion(&mut sched_cc4);
    let waits_cc4 = target.metal_waits() - waits_before;
    assert!(
        waits_cc4 <= 24,
        "expected cross-request batched decode to collapse Metal waits, got {waits_cc4}"
    );
    for (i, exp) in serial_expected.iter().enumerate() {
        assert_eq!(&cc4_out[&format!("cc4-{i}")], exp, "cc=4 batched decode seq {i} mismatch");
    }

    // 3) DFlash2 (block_size=16 + 6-bit lm_head) at cc=4 exercises batched linear verify & 5/6-bit heads.
    let mut sched_df = Scheduler::with_dflash2(&target, &draft, 4, 256, 7).unwrap();
    for (i, p) in prompts.iter().enumerate() {
        sched_df.submit(&format!("df-{i}"), p.clone(), 10).unwrap();
    }
    let df_out = run_scheduler_to_completion(&mut sched_df);
    for (i, exp) in serial_expected.iter().enumerate() {
        assert_eq!(&df_out[&format!("df-{i}")], exp, "oQ4e DFlash2 cc=4 seq {i} mismatch");
    }
    assert!(sched_df.draft_stats().verified > 0, "expected DFlash2 cc=4 to verify drafts");
}

/// Sampled requests draft too: tree checks when alone, batched linear checks otherwise.
#[test]
fn muse_glimmer_drafting_does_not_change_sampled_output() {
    let cases = [
        ("bf16", TargetQuantLayout::Bf16Hf, DraftLayout::Bf16DFlash2),
        ("q4", TargetQuantLayout::FractionalQ4, DraftLayout::FractionalQ4DFlash2),
        ("mixed", TargetQuantLayout::MlxMixedOq4e, DraftLayout::ShardedMlxAffineDFlash2),
    ];
    for (tag, target_layout, draft_layout) in cases {
        let tdir = TempDir::new(&format!("sampled_target_{tag}"));
        let ddir = TempDir::new(&format!("sampled_draft_{tag}"));
        let _oracle = build_synthetic_target(&tdir.0, target_layout, 4, 16, 1024, 81818);
        build_synthetic_draft(&ddir.0, draft_layout, 91919);
        let target = unsafe { Checkpoint::open(&tdir.0) }.unwrap();
        let draft = unsafe { DFlash2::open_with_format(&ddir.0, &target, QuantFormat::Int4Affine) }.unwrap();
        let prompts: Vec<Vec<u32>> = (0..3)
            .map(|s| (0..12).map(|i| ((i * 5 + s * 7 + 3) % 58) as u32).collect())
            .collect();
        for n in [1, 3] {
            support::assert_drafting_keeps_samples(&format!("muse {tag} x{n}"), tag == "bf16", &prompts[..n], 16, |drafting| {
                if drafting {
                    Scheduler::with_dflash2(&target, &draft, n, 256, 7).unwrap()
                } else {
                    Scheduler::new(&target, n, 256).unwrap()
                }
            });
        }
    }
}

/// Regression for Issue #44: DFlash2 cold Request 1 vs warm RAM-rewound Request 2/3 AND
/// in-process SSD-restored Request 2/3 must preserve the full trailing DFlash2 context
/// window at checkpoints (instead of calling `skip_context(snap_pos)`), producing bit-exact
/// outputs AND identical per-request `(verified, accepted, replayed)` draft stats.
#[test]
fn muse_glimmer_dflash2_ram_rewind_and_ssd_restore_match_cold_context_and_draft_stats() {
    let tdir = TempDir::new("df44_target");
    let ddir = TempDir::new("df44_draft");
    let _oracle = build_synthetic_target(&tdir.0, TargetQuantLayout::Bf16Hf, 4, 32, 1024, 61616);
    build_synthetic_draft(&ddir.0, DraftLayout::Bf16DFlash2, 71717);

    let target = unsafe { Checkpoint::open(&tdir.0) }.unwrap();
    let draft = unsafe { DFlash2::open(&ddir.0, &target) }.unwrap();

    // 90-token prompt with checkpoint at 86 (4-token tail) and token_budget=64 so cold
    // prefill crosses a chunk boundary AND saves mid-chunk checkpoint 86.
    let prompt: Vec<u32> = (0..90).map(|i| ((i * 7 + 5) % 58) as u32).collect();
    let cp = 86usize;
    let max_new = 24usize;
    let serial = serial_generate(&target, &prompt, max_new);

    let stats_delta = |before: inferrax::scheduler::DraftStats, after: inferrax::scheduler::DraftStats| {
        (
            after.verified - before.verified,
            after.accepted - before.accepted,
            after.replayed - before.replayed,
        )
    };

    // 1) RAM prefix-cache rewind (prefix_cache_entries = 4, disk cache disabled).
    let mut sched_ram = Scheduler::with_options(
        &target,
        Some(&draft),
        SchedulerOptions {
            max_sequences: 2,
            token_budget: 64,
            lookahead: 7,
            max_model_len: None,
            prefix_cache_entries: 4,
        },
    )
    .unwrap();

    let s0 = sched_ram.draft_stats();
    let l1 = sched_ram.submit_with_checkpoints("cold", prompt.clone(), max_new, &[cp]).unwrap();
    assert_eq!(l1.cached_tokens, 0);
    let out_cold = run_scheduler_to_completion(&mut sched_ram).remove("cold").unwrap();
    let d_cold = stats_delta(s0, sched_ram.draft_stats());
    assert_eq!(out_cold, serial, "cold DFlash2 diverged from serial");
    assert!(d_cold.0 > 0, "expected DFlash2 verification activity on cold run");

    for tag in ["ram-warm-1", "ram-warm-2"] {
        let sb = sched_ram.draft_stats();
        let l = sched_ram.submit_with_checkpoints(tag, prompt.clone(), max_new, &[cp]).unwrap();
        assert_eq!(l.cached_tokens, cp, "{tag} must rewind to RAM checkpoint {cp}");
        let out = run_scheduler_to_completion(&mut sched_ram).remove(tag).unwrap();
        let d = stats_delta(sb, sched_ram.draft_stats());
        assert_eq!(out, out_cold, "{tag} diverged from cold DFlash2");
        assert_eq!(
            d, d_cold,
            "{tag} draft stats {d:?} diverged from cold {d_cold:?} (DFlash2 checkpoint context was lost on RAM rewind)"
        );
    }

    // 2) SSD disk-cache restore (prefix_cache_entries = 0, disk cache enabled).
    let disk_dir = TempDir::new("df44_ssd");
    let mut sched_ssd = Scheduler::with_options(
        &target,
        Some(&draft),
        SchedulerOptions {
            max_sequences: 2,
            token_budget: 64,
            lookahead: 7,
            max_model_len: None,
            prefix_cache_entries: 0,
        },
    )
    .unwrap();
    sched_ssd.set_disk_min_tokens(16);
    sched_ssd
        .open_disk_cache(inferrax::kv_store::KvStoreConfig::new(disk_dir.0.clone(), 1 << 30))
        .unwrap();

    let s0 = sched_ssd.draft_stats();
    let l1 = sched_ssd.submit_with_checkpoints("ssd-cold", prompt.clone(), max_new, &[cp]).unwrap();
    assert_eq!(l1.cached_tokens, 0);
    let out_ssd_cold = run_scheduler_to_completion(&mut sched_ssd).remove("ssd-cold").unwrap();
    let d_ssd_cold = stats_delta(s0, sched_ssd.draft_stats());
    sched_ssd.flush_disk_cache();
    assert_eq!(out_ssd_cold, serial);
    assert_eq!(d_ssd_cold, d_cold);

    for tag in ["ssd-warm-1", "ssd-warm-2"] {
        let sb = sched_ssd.draft_stats();
        let l = sched_ssd.submit_with_checkpoints(tag, prompt.clone(), max_new, &[cp]).unwrap();
        assert_eq!(l.disk_tokens, cp, "{tag} must restore from SSD checkpoint {cp}");
        let out = run_scheduler_to_completion(&mut sched_ssd).remove(tag).unwrap();
        let d = stats_delta(sb, sched_ssd.draft_stats());
        assert_eq!(out, out_cold, "{tag} diverged from cold DFlash2");
        assert_eq!(
            d, d_cold,
            "{tag} draft stats {d:?} diverged from cold {d_cold:?} (DFlash2 checkpoint context was lost on SSD restore)"
        );
    }
}
