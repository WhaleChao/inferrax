use inferrax::{Checkpoint, KvCacheMode, greedy_token, kv_store::{KvStore, KvStoreConfig}};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

mod support;

struct Fixture(PathBuf);

impl Fixture {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "emlx-mistral5-kv-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn json(&self, name: &str, value: Value) {
        fs::write(self.0.join(name), value.to_string()).unwrap();
    }

    fn shard(&self, name: &str, header: Value, bytes: &[u8]) {
        let mut h = header.to_string();
        while !h.len().is_multiple_of(8) { h.push(' '); }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(bytes);
        fs::write(self.0.join(name), out).unwrap();
    }

    fn open(&self) -> Checkpoint {
        // SAFETY: fixture owns its shard and never modifies it while mapped.
        unsafe { Checkpoint::open(&self.0) }.unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

struct Builder {
    header: serde_json::Map<String, Value>,
    bytes: Vec<u8>,
}

impl Builder {
    fn new() -> Self { Self { header: serde_json::Map::new(), bytes: Vec::new() } }

    fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(raw);
        self.header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.bytes.len()]}),
        );
    }

    fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.add_raw(name, "F32", shape, &raw);
    }

    fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        self.add_raw(name, "BF16", shape, &raw);
    }

    fn add_q8(&mut self, base: &str, rows: usize, cols: usize, seed: usize) {
        let groups = cols / 64;
        let codes: Vec<u8> = (0..rows * cols)
            .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 31) ^ (seed * 29)) & 0xff) as u8)
            .collect();
        let scales: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0x3900u16 + ((g + seed) % 7) as u16 * 8)).to_le_bytes())
            .collect();
        let biases: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8)).to_le_bytes())
            .collect();
        self.add_raw(&format!("{base}.weight"), "U32", &[rows, cols / 4], &codes);
        self.add_raw(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
        self.add_raw(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
    }

    fn add_mxfp4_switch(&mut self, base: &str, experts: usize, rows: usize, cols: usize, seed: usize) {
        // MXFP4: 2 elements per byte (packed in U32 => cols/8 words) + E8M0 scale byte per 32 cols.
        let words = cols / 8;
        let groups = cols / 32;
        let codes: Vec<u8> = (0..experts * rows * words * 4)
            .map(|i| ((i.wrapping_mul(13 + seed) ^ (i / 19) ^ (seed * 7)) & 0xff) as u8)
            .collect();
        let scales: Vec<u8> = (0..experts * rows * groups)
            .map(|g| (124 + ((g + seed) % 5)) as u8)
            .collect();
        self.add_raw(&format!("{base}.weight"), "U32", &[experts, rows, words], &codes);
        self.add_raw(&format!("{base}.scales"), "U8", &[experts, rows, groups], &scales);
    }
}

/// Build a synthetic GPU-resident Mistral Large 5 fixture with:
///  - Layer 0: linear_attention (Gated DeltaProduct) + dense FFN
///  - Layer 1: full_attention (MQA + DSA sparse indexer, topk=16) + dense FFN
///  - Optional built-in MTP head (`language_model.mtp.*` with MXFP4 MoE + indexer).
fn build_mistral5_fixture(with_mtp: bool) -> Fixture {
    let f = Fixture::new(if with_mtp { "mtp" } else { "base" });
    let hidden = 512usize;
    let vocab = 8usize;
    let heads = 16usize;
    let dim = 256usize;
    let lin_heads = 4usize;
    let dk = 128usize;
    let dv = 64usize;
    let steps = 3usize;
    let kernel = 4usize;
    let channels = lin_heads * (dk + steps * dk + steps * dv);
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let idx_topk = 16usize;
    let dense_inter = 512usize;
    let experts = 8usize;
    let top_k = 2usize;
    let latent = 256usize;
    let moe_inter = 512usize;

    let mut qcfg = serde_json::Map::new();
    qcfg.insert("bits".into(), json!(8));
    qcfg.insert("group_size".into(), json!(64));
    qcfg.insert("mode".into(), json!("affine"));
    if with_mtp {
        for p in ["w1", "w2"] {
            qcfg.insert(
                format!("language_model.mtp.layers.0.mlp.switch_mlp.{p}"),
                json!({"bits": 4, "group_size": 32, "mode": "mxfp4"}),
            );
        }
    }
    f.json("config.json", json!({
        "quantization": Value::Object(qcfg),
        "text_config": {
            "model_type": "mistral_large5",
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "ffn_layer_types": ["dense", "dense"],
            "head_dim": dim,
            "v_head_dim": dim,
            "num_attention_heads": heads,
            "num_key_value_heads": 1,
            "tie_word_embeddings": false,
            "num_residual_streams": 3,
            "wide_residual_max_forget": 0.5,
            "rms_norm_eps": 1e-6,
            "index_topk": idx_topk,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_dim,
            "linear_num_key_heads": lin_heads,
            "linear_num_value_heads": lin_heads,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "linear_num_householder": steps,
            "linear_conv_kernel_dim": kernel,
            "scoring_func": "sigmoid",
            "router_bias_space": "score",
            "norm_topk_prob": true,
            "use_load_balancing_bias": true,
            "n_shared_experts": 1,
            "activation_tanh_clamp_scale": 16.0,
            "n_routed_experts": experts,
            "num_experts_per_tok": top_k,
            "moe_latent_size": latent,
            "moe_intermediate_size": moe_inter,
            "intermediate_size": dense_inter,
            "routed_scaling_factor": 1.25
        }
    }));

    let mut b = Builder::new();
    let emb: Vec<f32> = (0..vocab * hidden)
        .map(|i| {
            let (tok, c) = (i / hidden, i % hidden);
            let sgn = if (tok * 5 + c) % 3 == 0 { -1.0 } else { 1.0 };
            sgn * (((tok * 13 + c * 7) % 11 + 1) as f32) * 0.05
        })
        .collect();
    b.add_f32("model.embed_tokens.weight", &[vocab, hidden], &emb);
    b.add_q8("lm_head", vocab, hidden, 1);
    b.add_f32("model.norm.weight", &[hidden], &vec![1.0; hidden]);
    b.add_f32("model.wide_residual_readout.read_logit", &[3], &[0.1, -0.2, 0.3]);

    for li in 0..2usize {
        let l = format!("model.layers.{li}");
        for r in ["attention", "ffn"] {
            for op in ["read", "write", "retention"] {
                b.add_f32(&format!("{l}.{r}_wide_residual.{op}_logit"), &[3], &[0.05, -0.1, 0.15]);
            }
        }
        b.add_f32(&format!("{l}.input_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l}.post_attention_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_q8(&format!("{l}.mlp.w1"), dense_inter, hidden, 10 + li * 5);
        b.add_q8(&format!("{l}.mlp.w2"), hidden, dense_inter, 11 + li * 5);

        if li == 0 {
            let conv_w: Vec<f32> = (0..channels * kernel)
                .map(|i| ((((i * 19) % 13) as f32) - 6.0) * 0.03)
                .collect();
            b.add_f32(&format!("{l}.self_attn.conv1d.weight"), &[channels, kernel, 1], &conv_w);
            b.add_f32(&format!("{l}.self_attn.A_log"), &[lin_heads], &[-2.2, -1.7, -2.5, -1.9]);
            b.add_f32(&format!("{l}.self_attn.dt_bias"), &[lin_heads], &[0.1, -0.2, 0.05, 0.15]);
            b.add_f32(&format!("{l}.self_attn.o_norm.weight"), &[lin_heads * dv], &vec![1.0; lin_heads * dv]);
            b.add_q8(&format!("{l}.self_attn.wqkv_gate"), channels + lin_heads * dv, hidden, 2);
            let beta_w: Vec<f32> = (0..lin_heads * (1 + steps) * hidden)
                .map(|i| ((((i * 23) % 17) as f32) - 8.0) * 0.01)
                .collect();
            b.add_bf16(&format!("{l}.self_attn.w_decay_beta.weight"), &[lin_heads * (1 + steps), hidden], &beta_w);
            b.add_q8(&format!("{l}.self_attn.o_proj"), hidden, lin_heads * dv, 3);
        } else {
            b.add_q8(&format!("{l}.self_attn.qkv_proj"), (heads + 2) * dim, hidden, 4);
            b.add_q8(&format!("{l}.self_attn.o_proj"), hidden, heads * dim, 5);
            b.add_q8(&format!("{l}.self_attn.indexer.wq_b"), idx_heads * idx_dim, hidden, 6);
            let wk: Vec<f32> = (0..idx_dim * hidden).map(|i| ((((i * 29) % 19) as f32) - 9.0) * 0.01).collect();
            let wp: Vec<f32> = (0..idx_heads * hidden).map(|i| ((((i * 31) % 15) as f32) - 7.0) * 0.01).collect();
            b.add_bf16(&format!("{l}.self_attn.indexer.wk.weight"), &[idx_dim, hidden], &wk);
            b.add_bf16(&format!("{l}.self_attn.indexer.weights_proj.weight"), &[idx_heads, hidden], &wp);
            b.add_f32(&format!("{l}.self_attn.indexer.q_input_norm.weight"), &[hidden], &vec![1.0; hidden]);
            b.add_f32(&format!("{l}.self_attn.indexer.q_input_norm.bias"), &[hidden], &vec![0.0; hidden]);
            b.add_f32(&format!("{l}.self_attn.indexer.k_norm.weight"), &[idx_dim], &vec![1.0; idx_dim]);
            b.add_f32(&format!("{l}.self_attn.indexer.k_norm.bias"), &[idx_dim], &vec![0.0; idx_dim]);
        }
    }

    if with_mtp {
        let mtp = "mtp";
        let l0 = "mtp.layers.0";
        b.add_f32(&format!("{mtp}.norm_e.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{mtp}.norm_h.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{mtp}.norm.weight"), &[hidden], &vec![1.0; hidden]);
        let eagle: Vec<f32> = (0..hidden * (2 * hidden))
            .map(|i| ((((i * 11) % 17) as f32) - 8.0) * 0.005)
            .collect();
        b.add_bf16(&format!("{mtp}.eagle_linear.weight"), &[hidden, 2 * hidden], &eagle);
        b.add_f32(&format!("{l0}.input_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l0}.post_attention_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l0}.mlp.shortcut_norm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l0}.mlp.routed_expert_norm.weight"), &[latent], &vec![1.0; latent]);
        b.add_f32(&format!("{l0}.mlp.router_biases"), &[experts], &[0.01, -0.01, 0.02, -0.02, 0.01, 0.0, -0.01, 0.02]);

        b.add_q8(&format!("{l0}.self_attn.qkv_proj"), (heads + 2) * dim, hidden, 21);
        b.add_q8(&format!("{l0}.self_attn.o_proj"), hidden, heads * dim, 22);
        b.add_q8(&format!("{l0}.self_attn.indexer.wq_b"), idx_heads * idx_dim, hidden, 23);
        let wk: Vec<f32> = (0..idx_dim * hidden).map(|i| ((((i * 23) % 19) as f32) - 9.0) * 0.01).collect();
        let wp: Vec<f32> = (0..idx_heads * hidden).map(|i| ((((i * 27) % 15) as f32) - 7.0) * 0.01).collect();
        b.add_bf16(&format!("{l0}.self_attn.indexer.wk.weight"), &[idx_dim, hidden], &wk);
        b.add_bf16(&format!("{l0}.self_attn.indexer.weights_proj.weight"), &[idx_heads, hidden], &wp);
        b.add_f32(&format!("{l0}.self_attn.indexer.q_input_norm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l0}.self_attn.indexer.q_input_norm.bias"), &[hidden], &vec![0.0; hidden]);
        b.add_f32(&format!("{l0}.self_attn.indexer.k_norm.weight"), &[idx_dim], &vec![1.0; idx_dim]);
        b.add_f32(&format!("{l0}.self_attn.indexer.k_norm.bias"), &[idx_dim], &vec![0.0; idx_dim]);

        let gate_w: Vec<f32> = (0..experts * hidden)
            .map(|i| ((((i / hidden * 37 + (i % hidden) * 11) % 19) as f32) - 9.0) * 0.01)
            .collect();
        b.add_bf16(&format!("{l0}.mlp.gate.weight"), &[experts, hidden], &gate_w);
        b.add_q8(&format!("{l0}.mlp.routed_expert_down_proj"), latent, hidden, 24);
        b.add_q8(&format!("{l0}.mlp.routed_expert_up_proj"), hidden, latent, 25);
        b.add_q8(&format!("{l0}.mlp.shared_experts.w1"), dense_inter, hidden, 26);
        b.add_q8(&format!("{l0}.mlp.shared_experts.w2"), hidden, dense_inter, 27);
        b.add_mxfp4_switch(&format!("{l0}.mlp.switch_mlp.w1"), experts, moe_inter, latent, 3);
        b.add_mxfp4_switch(&format!("{l0}.mlp.switch_mlp.w2"), experts, latent, moe_inter, 5);
    }

    f.shard("model.safetensors", Value::Object(b.header), &b.bytes);
    f
}

fn greedy_cont(dec: &mut inferrax::Decoder<'_>, first_logits: Vec<f32>, steps: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(steps);
    let mut logits = first_logits;
    for i in 0..steps {
        let tok = greedy_token(&logits).unwrap();
        out.push(tok);
        if i + 1 < steps {
            logits = dec.step(tok).unwrap();
        }
    }
    out
}

/// Sampled requests draft with MTP too, alone and batched.
#[test]
fn mistral5_drafting_does_not_change_sampled_output() {
    let f = build_mistral5_fixture(true);
    let mut ckpt = f.open();
    ckpt.set_shared_cache_bytes(128 << 20);
    ckpt.set_expert_cache_bytes(128 << 20).unwrap();
    let prompts: Vec<Vec<u32>> = (0..2)
        .map(|s| (0..20).map(|i| ((i * 5 + i / 3 + s * 3 + 1) % 8) as u32).collect())
        .collect();
    for n in [1, 2] {
        support::assert_drafting_keeps_samples(&format!("mistral5 x{n}"), true, &prompts[..n], 12, |drafting| {
            inferrax::scheduler::Scheduler::with_lookahead(&ckpt, n, 256, if drafting { 3 } else { 0 }).unwrap()
        });
    }
}

#[test]
fn mistral5_gpu_ssd_prefix_roundtrip_gdp_mqa_indexer_and_mtp() {
    let vocab = 8usize;
    // 44 tokens: spans > 2 GDP chunks and > index_topk=16 so sparse DSA indexer is active.
    let prompt: Vec<u32> = (0..44).map(|i| ((i * 5 + i / 3 + 1) % vocab) as u32).collect();
    let p = 29usize;

    // 1) Base GPU Mistral5 (GDP + MQA + DSA indexer), FP16 and INT8 KV (Mistral5 uses FP16 for both).
    let f_base = build_mistral5_fixture(false);
    for kv_mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = f_base.open();
        ckpt.set_kv_cache(kv_mode);
        ckpt.set_shared_cache_bytes(128 << 20);
        ckpt.set_expert_cache_bytes(64 << 20).unwrap();

        let dir = Fixture::new(&format!("store-base-{kv_mode:?}"));
        let mut cold = ckpt.decoder().unwrap();
        let cold_l = cold.prefill(&prompt).unwrap();
        let expected = greedy_cont(&mut cold, cold_l, 6);

        let fp = ckpt.kv_fingerprint(cold.context_limit(), "");
        {
            let store = KvStore::open(KvStoreConfig::new(dir.0.clone(), 64 << 20), fp).unwrap();
            let mut a = ckpt.decoder().unwrap();
            a.prefill(&prompt[..p]).unwrap();
            a.persist_prefix(&store, &prompt[..p], &[]).unwrap();
            eprintln!("mistral5 base kv={kv_mode:?} pos={p} exported_bytes={}", store.stats().bytes);
            assert_eq!(store.stats().entries, 1);
            assert!(store.stats().bytes > 0);
        }
        let store2 = KvStore::open(KvStoreConfig::new(dir.0.clone(), 64 << 20), fp).unwrap();
        let mut b = ckpt.decoder().unwrap();
        let restored = b.restore_prefix(&store2, &prompt, &[]).unwrap();
        assert_eq!(restored, p);
        let b_l = b.prefill(&prompt[p..]).unwrap();
        let got = greedy_cont(&mut b, b_l, 6);
        assert_eq!(got, expected, "Mistral5 base {kv_mode:?}: continuation diverged from cold");
    }

    // 2) CPU engine must cleanly refuse export (`None` -> Err).
    {
        let cpu_ckpt = f_base.open();
        let dir = Fixture::new("store-cpu");
        let mut d = cpu_ckpt.decoder().unwrap();
        d.prefill(&prompt[..8]).unwrap();
        let fp = cpu_ckpt.kv_fingerprint(d.context_limit(), "");
        let store = KvStore::open(KvStoreConfig::new(dir.0.clone(), 16 << 20), fp).unwrap();
        assert!(d.persist_prefix(&store, &prompt[..8], &[]).is_err());
    }

    // 3) GPU Mistral5 with built-in MTP enabled:
    //    (a) Persist after prefill(&prompt[..p]) -> fresh B restores, continues prefill, and
    //        produces identical MTP drafts + verified greedy continuation to cold.
    //    (b) Persist after an MTP propose + verify + step cycle (`committed_pos > 0`, clean GDP)
    //        -> fresh B restores MTP KV + indexer + CPU state and matches drafts & continuation.
    let f_mtp = build_mistral5_fixture(true);
    for kv_mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = f_mtp.open();
        ckpt.set_kv_cache(kv_mode);
        ckpt.set_shared_cache_bytes(128 << 20);
        ckpt.set_expert_cache_bytes(128 << 20).unwrap();

        let mut cold = ckpt.decoder().unwrap();
        assert!(cold.has_builtin_mtp(), "expected Mistral5 builtin MTP");
        cold.enable_mtp().unwrap();
        let cold_l = cold.prefill(&prompt).unwrap();
        let cold_first = greedy_token(&cold_l).unwrap();
        let cold_drafts = cold.propose_mtp(cold_first, 3).unwrap();
        assert!(!cold_drafts.is_empty(), "expected Mistral5 MTP to propose drafts");
        let expected = greedy_cont(&mut cold, cold_l, 6);

        let fp = ckpt.kv_fingerprint(cold.context_limit(), "mtp");
        // (a) Persist right after prefill(&prompt[..p]).
        let dir_a = Fixture::new(&format!("store-mtp-a-{kv_mode:?}"));
        {
            let store = KvStore::open(KvStoreConfig::new(dir_a.0.clone(), 64 << 20), fp).unwrap();
            let mut a = ckpt.decoder().unwrap();
            a.enable_mtp().unwrap();
            a.prefill(&prompt[..p]).unwrap();
            a.persist_prefix(&store, &prompt[..p], &[]).unwrap();
            eprintln!("mistral5 mtp(prefill) kv={kv_mode:?} pos={p} exported_bytes={}", store.stats().bytes);
        }
        let store2 = KvStore::open(KvStoreConfig::new(dir_a.0.clone(), 64 << 20), fp).unwrap();
        let mut b = ckpt.decoder().unwrap();
        b.enable_mtp().unwrap();
        assert_eq!(b.restore_prefix(&store2, &prompt, &[]).unwrap(), p);
        let b_l = b.prefill(&prompt[p..]).unwrap();
        let mut cur = greedy_token(&b_l).unwrap();
        assert_eq!(cur, cold_first);
        let b_drafts = b.propose_mtp(cur, 3).unwrap();
        assert_eq!(b_drafts, cold_drafts, "Mistral5 MTP(a) {kv_mode:?}: restored drafts diverged from cold");
        let mut got = vec![cur];
        for t in b.verify_greedy(cur, &b_drafts).unwrap() {
            if got.len() < expected.len() { got.push(t); cur = t; }
        }
        while got.len() < expected.len() {
            let drafts = b.propose_mtp(cur, 3).unwrap();
            for t in b.verify_greedy(cur, &drafts).unwrap() {
                if got.len() < expected.len() { got.push(t); cur = t; }
            }
        }
        assert_eq!(got, expected, "Mistral5 MTP(a) {kv_mode:?}: restored MTP+verify diverged from cold");

        // (b) Persist after propose_mtp + verify_greedy + 1 clean step (`committed_pos > 0`, `pending_gdp_restore == None`).
        let dir_b = Fixture::new(&format!("store-mtp-b-{kv_mode:?}"));
        let mut history = prompt.clone();
        let persisted_len: usize;
        let expected_after: Vec<u32>;
        let expected_drafts_after: Vec<u32>;
        {
            let store = KvStore::open(KvStoreConfig::new(dir_b.0.clone(), 64 << 20), fp).unwrap();
            let mut a = ckpt.decoder().unwrap();
            a.enable_mtp().unwrap();
            let a_l = a.prefill(&prompt).unwrap();
            let first = greedy_token(&a_l).unwrap();
            let d0 = a.propose_mtp(first, 3).unwrap();
            let v0 = a.verify_greedy(first, &d0).unwrap();
            history.push(first);
            history.extend_from_slice(&v0[..v0.len() - 1]);
            // Run one normal step with the last verified token to flush any deferred GDP restore cleanly.
            let next_tok = *v0.last().unwrap();
            let l_after = a.step(next_tok).unwrap();
            history.push(next_tok);
            persisted_len = history.len();
            assert_eq!(a.position(), Some(persisted_len));
            a.persist_prefix(&store, &history, &[]).unwrap();
            eprintln!("mistral5 mtp(committed) kv={kv_mode:?} pos={persisted_len} exported_bytes={}", store.stats().bytes);

            let anchor_a = greedy_token(&l_after).unwrap();
            expected_drafts_after = a.propose_mtp(anchor_a, 3).unwrap();
            let mut ea = vec![anchor_a];
            let mut cur_a = anchor_a;
            for t in a.verify_greedy(cur_a, &expected_drafts_after).unwrap() {
                if ea.len() < 6 { ea.push(t); cur_a = t; }
            }
            while ea.len() < 6 {
                let da = a.propose_mtp(cur_a, 3).unwrap();
                for t in a.verify_greedy(cur_a, &da).unwrap() {
                    if ea.len() < 6 { ea.push(t); cur_a = t; }
                }
            }
            expected_after = ea;
        }
        let store_b2 = KvStore::open(KvStoreConfig::new(dir_b.0.clone(), 64 << 20), fp).unwrap();
        let mut b2 = ckpt.decoder().unwrap();
        b2.enable_mtp().unwrap();
        let mut query = history.clone();
        query.push(expected_after[0]);
        assert_eq!(b2.restore_prefix(&store_b2, &query, &[]).unwrap(), persisted_len);
        let b2_drafts = b2.propose_mtp(expected_after[0], 3).unwrap();
        assert_eq!(b2_drafts, expected_drafts_after, "Mistral5 MTP(b) {kv_mode:?}: committed MTP drafts diverged");
        let mut got_b2 = vec![expected_after[0]];
        let mut cur_b2 = expected_after[0];
        for t in b2.verify_greedy(cur_b2, &b2_drafts).unwrap() {
            if got_b2.len() < expected_after.len() { got_b2.push(t); cur_b2 = t; }
        }
        while got_b2.len() < expected_after.len() {
            let db = b2.propose_mtp(cur_b2, 3).unwrap();
            for t in b2.verify_greedy(cur_b2, &db).unwrap() {
                if got_b2.len() < expected_after.len() { got_b2.push(t); cur_b2 = t; }
            }
        }
        assert_eq!(got_b2, expected_after, "Mistral5 MTP(b) {kv_mode:?}: committed MTP continuation diverged");

        // Negative: non-MTP snapshot must be rejected by an MTP-enabled fresh decoder.
        let dir_nm = Fixture::new(&format!("store-nomtp-{kv_mode:?}"));
        {
            let store_nm = KvStore::open(KvStoreConfig::new(dir_nm.0.clone(), 64 << 20), fp).unwrap();
            let mut a_nm = ckpt.decoder().unwrap();
            a_nm.prefill(&prompt[..p]).unwrap();
            a_nm.persist_prefix(&store_nm, &prompt[..p], &[]).unwrap();
            let mut b_mtp = ckpt.decoder().unwrap();
            b_mtp.enable_mtp().unwrap();
            assert!(b_mtp.restore_prefix(&store_nm, &prompt, &[]).is_err());
        }
    }

    // 4) Malicious / corrupted metadata must never panic or over-allocate.
    {
        let mut ckpt = f_base.open();
        ckpt.set_shared_cache_bytes(128 << 20);
        ckpt.set_expert_cache_bytes(64 << 20).unwrap();
        let d0 = ckpt.decoder().unwrap();
        let fp = ckpt.kv_fingerprint(d0.context_limit(), "malicious");
        let crafted: &[(&str, Vec<u8>, Vec<Vec<u8>>)] = &[
            ("empty", vec![], vec![]),
            ("bad-version", vec![77, 0, 0, 0], vec![]),
            ("huge-layer-count", {
                let mut m = vec![1u8];
                m.extend_from_slice(&(d0.context_limit() as u64).to_le_bytes());
                m.extend_from_slice(&u64::MAX.to_le_bytes());
                m
            }, vec![]),
            ("truncated-with-payload", {
                let mut m = vec![1u8];
                m.extend_from_slice(&(d0.context_limit() as u64).to_le_bytes());
                m.extend_from_slice(&2u64.to_le_bytes());
                m
            }, vec![vec![0u8; 64]]),
        ];
        for (name, meta, payload) in crafted {
            let dir = Fixture::new(&format!("bad-{name}"));
            let store = KvStore::open(KvStoreConfig::new(dir.0.clone(), 16 << 20), fp).unwrap();
            assert!(store.submit(prompt[..4].to_vec(), vec![], 7, meta.clone(), Box::new(payload.clone()), false));
            store.flush();
            let mut dec = ckpt.decoder().unwrap();
            assert!(dec.restore_prefix(&store, &prompt, &[]).is_err(), "malicious meta {name} should fail");
            assert_eq!(dec.position(), None);
        }

        // Regression: crafted valid snapshot with inflated growable MQA `total` (4 * limit * kv_row)
        // must cap allocation safely without OOM and restore bit-exact.
        let dir_cap = Fixture::new("cap-bound-src");
        let store_src = KvStore::open(KvStoreConfig::new(dir_cap.0.clone(), 64 << 20), fp).unwrap();
        let mut a = ckpt.decoder().unwrap();
        a.prefill(&prompt[..4]).unwrap();
        a.persist_prefix(&store_src, &prompt[..4], &[]).unwrap();
        let hit = store_src.lookup(&prompt, &[]).unwrap();
        let (hdr, raw_bufs): (_, Vec<Vec<u8>>) = store_src
            .load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect()))
            .unwrap();
        // Inflate MQA layer 1's `state_buf` `total` field in meta (keeping `copy` valid):
        // meta layout: [v1:1][limit:8][n_layers:8] + layer0(GDP): [kind:4][has_idx:1][bool:1][tot:8][copy:8][idx_bool:1]
        // + layer1(MQA): [kind:4][has_idx:1][bool:1][tot:8][copy:8]...
        let mut big_meta = hdr.meta.clone();
        let layer1_tot_off = 1 + 8 + 8 + (4 + 1 + 1 + 8 + 8 + 1) + (4 + 1 + 1);
        let inflated_total = (4 * 2 * 64 * 2 * d0.context_limit()) as u64;
        big_meta[layer1_tot_off..layer1_tot_off + 8].copy_from_slice(&inflated_total.to_le_bytes());
        let dir_cap2 = Fixture::new("cap-bound-dst");
        let store_dst = KvStore::open(KvStoreConfig::new(dir_cap2.0.clone(), 64 << 20), fp).unwrap();
        assert!(store_dst.submit(prompt[..4].to_vec(), vec![], hdr.kind, big_meta, Box::new(raw_bufs), false));
        store_dst.flush();
        let mut b = ckpt.decoder().unwrap();
        assert_eq!(b.restore_prefix(&store_dst, &prompt, &[]).unwrap(), 4);
        let bl = b.prefill(&prompt[4..]).unwrap();
        let got = greedy_cont(&mut b, bl, 4);
        let mut cold = ckpt.decoder().unwrap();
        let cl = cold.prefill(&prompt).unwrap();
        let want = greedy_cont(&mut cold, cl, 4);
        assert_eq!(got, want, "cap-bounded Mistral5 restore must remain bit-exact");

        // Regression: crafted MTP meta with `committed_pos == pos` AND `last_target_h == Some(...)`
        // must be rejected cleanly (violates `cp + pending + last_target_h <= pos`).
        let mut ckpt_mtp = f_mtp.open();
        ckpt_mtp.set_kv_cache(KvCacheMode::Fp16);
        ckpt_mtp.set_shared_cache_bytes(128 << 20);
        ckpt_mtp.set_expert_cache_bytes(128 << 20).unwrap();
        let mut a_m = ckpt_mtp.decoder().unwrap();
        a_m.enable_mtp().unwrap();
        let fp_m = ckpt_mtp.kv_fingerprint(a_m.context_limit(), "mtp-bad");
        let dir_m1 = Fixture::new("mtp-bad-src");
        let st_m1 = KvStore::open(KvStoreConfig::new(dir_m1.0.clone(), 64 << 20), fp_m).unwrap();
        a_m.prefill(&prompt[..4]).unwrap();
        a_m.persist_prefix(&st_m1, &prompt[..4], &[]).unwrap();
        let hit_m = st_m1.lookup(&prompt, &[]).unwrap();
        let (hdr_m, bufs_m): (_, Vec<Vec<u8>>) = st_m1
            .load(&hit_m, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect()))
            .unwrap();
        // Locate MTP `committed_pos` (after layers + tag=1 + active=1):
        // layer0(GDP)=23B, layer1(MQA+idx)=39B -> mtp_off = 17 + 23 + 39 = 79; tag(1), active(1), cp(8).
        let mut bad_m = hdr_m.meta.clone();
        let cp_off = 17 + 23 + 39 + 2;
        assert_eq!(u64::from_le_bytes(bad_m[cp_off..cp_off + 8].try_into().unwrap()), 0);
        // Set `cp = 4` (== pos!) while `last_target_h` is already `Some` -> must reject!
        bad_m[cp_off..cp_off + 8].copy_from_slice(&4u64.to_le_bytes());
        let dir_m2 = Fixture::new("mtp-bad-dst");
        let st_m2 = KvStore::open(KvStoreConfig::new(dir_m2.0.clone(), 64 << 20), fp_m).unwrap();
        assert!(st_m2.submit(prompt[..4].to_vec(), vec![], hdr_m.kind, bad_m, Box::new(bufs_m), false));
        st_m2.flush();
        let mut b_m = ckpt_mtp.decoder().unwrap();
        b_m.enable_mtp().unwrap();
        assert!(
            b_m.restore_prefix(&st_m2, &prompt, &[]).is_err(),
            "Mistral5 MTP cp == pos with last_target_h == Some must be rejected"
        );
    }
}
