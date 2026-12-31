use inferrax::{Checkpoint, GenerationControls, SamplingParams, ToolCallMarkers, ToolNameGrammar, scheduler::{Event, Scheduler, SchedulerOptions}};
use serde_json::json;
use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

// A real one-layer recurrent model: [1] predicts 1, but [0, 1] predicts 0.
// This makes prompt chunking and accidental state sharing observable.
struct Fixture(PathBuf);
impl Fixture {
    fn new(limit: usize, eos: &[u32], bad_token: bool) -> Self {
        Self::with_head(limit, eos, bad_token, &[1.,0.,0.,1.,-1.,-1.])
    }
    fn with_head(limit: usize, eos: &[u32], bad_token: bool, head: &[f32]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("emlx-scheduler-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&dir).unwrap();
        let f = Self(dir);
        fs::write(f.0.join("config.json"), json!({
            "model_type":"qwen3_next", "num_hidden_layers":1, "hidden_size":2,
            "linear_num_key_heads":1, "linear_num_value_heads":1, "linear_key_head_dim":1,
            "linear_value_head_dim":1, "linear_conv_kernel_dim":2, "vocab_size":3,
            "max_position_embeddings":limit, "layer_types":["linear_attention"],
            "tie_word_embeddings":false,"rms_norm_eps":1e-6
        }).to_string()).unwrap();
        fs::write(f.0.join("generation_config.json"), json!({"eos_token_id":eos}).to_string()).unwrap();
        let mut header = json!({});
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize], values: &[f32]| {
            let start = data.len();
            assert_eq!(shape.iter().product::<usize>(), values.len());
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            header[name] = json!({"dtype":"F32", "shape":shape,"data_offsets":[start,data.len()]});
        };
        let bad = if bad_token { f32::NAN } else { 1. };
        add("model.embed_tokens.weight", &[3,2], &[1.,0.,0.,1.,bad,0.]);
        add("lm_head.weight", &[3,2], head);
        add("model.norm.weight", &[2], &[1.,1.]);
        let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
            add(&format!("model.layers.0.{name}"), shape, values);
        };
        layer("input_layernorm.weight", &[2], &[1.,1.]);
        layer("post_attention_layernorm.weight", &[2], &[1.,1.]);
        layer("linear_attn.in_proj_qkvz.weight", &[4,2], &[1.,0.,1.,0.,1.,0.,0.,1.]);
        layer("linear_attn.in_proj_ba.weight", &[2,2], &[0.;4]);
        layer("linear_attn.conv1d.weight", &[3,2,1], &[1.;6]);
        layer("linear_attn.A_log", &[1], &[0.]);
        layer("linear_attn.dt_bias", &[1], &[0.]);
        layer("linear_attn.norm.weight", &[1], &[1.]);
        layer("linear_attn.out_proj.weight", &[2,1], &[2.,0.]);
        for proj in ["gate", "up", "down"] {
            layer(&format!("mlp.{proj}_proj.weight"), &[2,2], &[0.;4]);
        }
        let mut header = header.to_string();
        while !header.len().is_multiple_of(8) { header.push(' '); }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(data);
        fs::write(f.0.join("model.safetensors"), bytes).unwrap();
        f
    }
    fn open(&self) -> Checkpoint {
        // SAFETY: this fixture owns its shards and never edits them while mapped.
        unsafe { Checkpoint::open(&self.0) }.unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) { fs::remove_dir_all(&self.0).unwrap(); }
}
fn tokens(events: &[Event]) -> Vec<(&str, u32, bool)> {
    events.iter().filter_map(|e| e.token.map(|t| (e.id.as_str(), t, e.finished))).collect()
}
fn drain(s: &mut Scheduler<'_>) -> Vec<Event> {
    let mut result = Vec::new();
    for _ in 0..100 {
        if s.is_empty() { return result; }
        result.extend(s.tick().unwrap());
    }
    panic!("scheduler failed to make progress");
}

#[test]
fn scheduler_batches_emitting_heads_with_fewer_waits_than_separate_sequences() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let prompts = [vec![0, 1], vec![1]];
    let before = c.metal_waits();
    let expected: Vec<Vec<u32>> = prompts.iter().map(|prompt| {
        let mut s = Scheduler::new(&c, 1, 8).unwrap();
        s.submit("single", prompt.clone(), 4).unwrap();
        let events = drain(&mut s);
        assert!(events.iter().all(|e| e.error.is_none()));
        events.iter().filter_map(|e| e.token).collect()
    }).collect();
    let separate_waits = c.metal_waits() - before;
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
        s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
    }
    let before = c.metal_waits();
    let before_batches = c.batched_dispatches();
    let events = drain(&mut s);
    let batched_waits = c.metal_waits() - before;
    assert_eq!(c.batched_dispatches() - before_batches, 4);
    assert!(events.iter().all(|e| e.error.is_none()));
    for (i, expected) in expected.iter().enumerate() {
        let actual: Vec<_> = events.iter().filter(|e| e.id == i.to_string())
            .filter_map(|e| e.token).collect();
        assert_eq!(&actual, expected);
    }
    assert!(batched_waits < separate_waits,
        "batched waits {batched_waits} must be fewer than separate waits {separate_waits}");
}

#[test]
fn scheduler_budget_chunks_prompt_and_defers_late_arrival() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 2).unwrap();
    s.submit("long", vec![0, 0, 0, 0, 1], 3).unwrap();
    assert!(s.tick().unwrap().is_empty()); // two prompt tokens
    s.submit("late", vec![1], 2).unwrap();
    assert!(s.tick().unwrap().is_empty()); // two more, no budget for late
    assert_eq!(c.batched_dispatches(), 0); // partial prompts never project
    assert_eq!(tokens(&s.tick().unwrap()), vec![("long", 0, false), ("late", 1, false)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("long", 0, false), ("late", 1, true)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("long", 0, true)]);
    assert!(s.is_empty());
    assert!(s.tick().unwrap().is_empty());
}

#[test]
fn scheduler_max_sequences_and_cancellation_release_capacity() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 4).unwrap();
    s.submit("running", vec![0], 5).unwrap();
    s.submit("waiting", vec![1], 2).unwrap();
    s.submit("cancel_waiting", vec![1], 2).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("running", 0, false)]);
    s.cancel("cancel_waiting").unwrap();
    s.cancel("running").unwrap();
    assert!(s.cancel("missing").is_err());
    let events = s.tick().unwrap();
    for id in ["running", "cancel_waiting"] {
        let e = events.iter().find(|e| e.id == id).unwrap();
        assert!(e.finished && e.token.is_none() && e.error.as_deref() == Some("cancelled"));
    }
    assert_eq!(tokens(&events), vec![("waiting", 1, false)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("waiting", 1, true)]);
    assert!(s.is_empty());
    s.submit("running", vec![1], 1).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("running", 1, true)]);
}

#[test]
fn scheduler_cancel_last_request_still_delivers_terminal_event() {
    let f = Fixture::new(8, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 1).unwrap();
    s.submit("only", vec![0, 1], 2).unwrap();
    assert!(s.tick().unwrap().is_empty());
    s.cancel("only").unwrap();
    assert!(s.submit("only", vec![1], 1).is_err());
    assert!(!s.is_empty());
    let events = s.tick().unwrap();
    assert_eq!(events.len(), 1);
    assert!(events[0].finished && events[0].token.is_none());
    assert!(s.is_empty());
}

#[test]
fn scheduler_isolated_sequences_match_independent_decoders_across_budgets() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let prompts = [vec![0, 1], vec![1], vec![1, 0, 1, 1]];
    let expected: Vec<Vec<u32>> = prompts.iter().map(|prompt| {
        let mut d = c.decoder().unwrap();
        let mut logits = d.prefill(prompt).unwrap();
        let mut out = Vec::new();
        for _ in 0..4 {
            let token = logits.iter().enumerate().max_by(|a,b|
                a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).unwrap().0 as u32;
            out.push(token);
            logits = d.step(token).unwrap();
        }
        out
    }).collect();
    for budget in [1, 2, 3, 8] {
        let mut s = Scheduler::new(&c, 3, budget).unwrap();
        for (i, prompt) in prompts.iter().enumerate() {
            s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
        }
        let events = drain(&mut s);
        for (i, expected) in expected.iter().enumerate() {
            let id = i.to_string();
            let ours: Vec<_> = events.iter().filter(|e| e.id == id).collect();
            assert!(ours.iter().all(|e| e.error.is_none()));
            assert_eq!(ours.iter().filter_map(|e| e.token).collect::<Vec<_>>(), *expected);
            assert_eq!(ours.iter().filter(|e| e.finished).count(), 1);
        }
    }
}

#[test]
fn scheduler_greedy_ties_choose_first_vocabulary_entry() {
    let f = Fixture::with_head(8, &[0], false, &[0.;6]);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 2).unwrap();
    s.submit("tie", vec![1], 3).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("tie", 0, true)]);
    assert!(s.is_empty());
}

#[test]
fn scheduler_samples_per_request_and_repeats_a_seed() {
    // All logits are equal, so greedy always picks token 0 and sampling is uniform.
    let f = Fixture::with_head(64, &[], false, &[0.;6]);
    let c = f.open();
    let run = |seeds: &[Option<u64>]| -> Vec<Vec<u32>> {
        let mut s = Scheduler::new(&c, 4, 8).unwrap();
        for (i, &seed) in seeds.iter().enumerate() {
            let sampling = match seed {
                Some(_) => SamplingParams { temperature: 1.0, seed, ..SamplingParams::GREEDY },
                None => SamplingParams::GREEDY,
            };
            let controls = GenerationControls { sampling, ..Default::default() };
            s.submit_with_controls(&i.to_string(), vec![1], 24, &[], None, controls).unwrap();
        }
        let events = drain(&mut s);
        assert!(events.iter().all(|e| e.error.is_none()), "{events:?}");
        (0..seeds.len()).map(|i| events.iter().filter(|e| e.id == i.to_string())
            .filter_map(|e| e.token).collect()).collect()
    };
    let out = run(&[Some(1), None, Some(2), Some(1)]);
    assert_eq!(out[1], [0; 24], "a greedy peer is unaffected");
    assert_eq!(out[0], out[3]);
    assert_ne!(out[0], out[2]);
    assert!((0..3).all(|t| out[0].contains(&t)), "{:?}", out[0]);
    assert_eq!(run(&[Some(1)])[0], out[0], "batching must not change a seeded result");

    let mut s = Scheduler::new(&c, 1, 8).unwrap();
    let sampling = SamplingParams { temperature: f32::NAN, ..SamplingParams::GREEDY };
    assert!(s.submit_with_controls("bad", vec![1], 1, &[], None, GenerationControls { sampling, ..Default::default() }).is_err());
}

#[test]
fn scheduler_restricts_tokens_after_a_tool_marker() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let markers = ToolCallMarkers { open: 1, close: None, think_open: None, think_close: None };
    // The model always repeats token 1. Only "ab" (tokens 0, 2) may follow it.
    let grammar = ToolNameGrammar::build(markers, &["ab".into()], |t| match t {
        "a" => Some(0),
        "b" => Some(2),
        _ => None,
    }).unwrap();
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    let controls = GenerationControls { tool_names: Some(std::sync::Arc::new(grammar)), ..Default::default() };
    s.submit_with_controls("tool", vec![1], 3, &[], None, controls).unwrap();
    s.submit("free", vec![1], 3).unwrap();
    let events = drain(&mut s);
    let of = |id: &str| events.iter().filter(|e| e.id == id).filter_map(|e| e.token).collect::<Vec<_>>();
    assert_eq!(of("free"), [1, 1, 1]);
    assert_eq!(of("tool"), [1, 0, 2]);
}

#[test]
fn scheduler_eos_context_limit_and_validation() {
    let f = Fixture::new(3, &[0, 1], false);
    let c = f.open();
    assert!(Scheduler::new(&c, 0, 2).is_err());
    assert!(Scheduler::new(&c, 2, 0).is_err());
    assert!(Scheduler::new(&c, usize::MAX, 1).is_err());
    assert!(Scheduler::new(&c, 1, usize::MAX).is_err());
    let mut s = Scheduler::new(&c, 2, 4).unwrap();
    assert!(s.submit("empty", vec![], 1).is_err());
    assert!(s.submit("zero", vec![0], 0).is_err());
    assert!(s.submit("bad", vec![3], 1).is_err());
    assert!(s.submit("too_many", vec![0], usize::MAX).is_err());
    assert!(s.submit("long", vec![0;4], 1).is_err());
    s.submit("a", vec![0], 20).unwrap();
    assert!(s.submit("a", vec![1], 1).is_err());
    s.submit("b", vec![1], 20).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("a", 0, true), ("b", 1, true)]);
    assert!(s.is_empty());
    let f = Fixture::new(3, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 1).unwrap();
    s.submit("context", vec![0, 1], 20).unwrap();
    let events = drain(&mut s);
    assert_eq!(events.len(), 2); // inputs at positions 0..3, final output need not be fed back
    assert!(events.last().unwrap().finished);
    assert!(events.iter().all(|e| e.error.is_none()));
}

#[test]
fn scheduler_model_error_isolated_to_failed_sequence() {
    let f = Fixture::new(32, &[], true);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 2).unwrap();
    s.submit("bad", vec![2], 4).unwrap();
    s.submit("good", vec![1], 2).unwrap();
    let events = s.tick().unwrap();
    let bad = events.iter().find(|e| e.id == "bad").unwrap();
    assert!(bad.finished && bad.token.is_none() && bad.error.is_some());
    assert_eq!(tokens(&events), vec![("good", 1, false)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("good", 1, true)]);
    assert!(s.is_empty());
    s.submit("replacement", vec![0, 1], 1).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("replacement", 0, true)]);
}

#[test]
fn scheduler_nonfinite_head_row_does_not_abort_healthy_peers() {
    // Token 1's normalized second component overflows this head; token 0's
    // second component is zero. The trunk itself remains finite for both.
    let f = Fixture::with_head(32, &[], false, &[1.,0.,0.,f32::MAX,-1.,-1.]);
    let mut c = f.open();
    for (budget, bad_index) in [0, 1 << 20].into_iter().flat_map(|b| (0..3).map(move |i| (b, i))) {
        c.set_shared_cache_bytes(budget);
        let mut s = Scheduler::new(&c, 3, 8).unwrap();
        for i in 0..3 {
            s.submit(&i.to_string(), vec![if i == bad_index { 1 } else { 0 }], 3).unwrap();
        }
        let events = drain(&mut s);
        for i in 0..3 {
            let own: Vec<_> = events.iter().filter(|e| e.id == i.to_string()).collect();
            if i == bad_index {
                assert_eq!(own.len(), 1);
                assert!(own[0].finished && own[0].token.is_none() && own[0].error.is_some());
            } else {
                assert!(own.iter().all(|e| e.error.is_none()));
                assert_eq!(own.iter().filter_map(|e| e.token).collect::<Vec<_>>(), vec![0;3]);
                assert!(own.last().unwrap().finished);
            }
        }
    }
    let mut d = c.decoder().unwrap();
    assert!(d.step(1).is_err());
    assert!(d.step(0).unwrap_err().contains("decoder cache invalid"));
    let mut d = c.decoder().unwrap();
    assert!(d.greedy(&[1]).is_err());
    assert!(d.greedy(&[0]).unwrap_err().contains("decoder cache invalid"));
}

#[test]
fn scheduler_bounds_head_groups_and_cancellation_removes_rows() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 10, 10).unwrap();
    for i in 0..10 {
        s.submit(&i.to_string(), vec![1], 3).unwrap();
    }
    let before = c.batched_dispatches();
    assert_eq!(tokens(&s.tick().unwrap()).len(), 10);
    assert_eq!(c.batched_dispatches() - before, 2);
    for i in 0..9 { s.cancel(&i.to_string()).unwrap(); }
    let before = c.batched_dispatches();
    let events = s.tick().unwrap();
    assert_eq!(tokens(&events), vec![("9", 1, false)]);
    assert_eq!(events.iter().filter(|e| e.error.as_deref() == Some("cancelled")).count(), 9);
    assert_eq!(c.batched_dispatches(), before);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("9", 1, true)]);
    assert!(s.is_empty());
}

#[test]
fn scheduler_prefix_cache_hits_match_fresh_decoder_bit_for_bit() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    s.set_prefix_cache_capacity(2);

    // Turn 1: miss, processes [0, 1] and generates 3 tokens -> caches [0, 1, t0, t1] (4 tokens).
    assert_eq!(s.submit_with_cache("t1", vec![0, 1], 3).unwrap(), 0);
    let out1: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out1.len(), 3);
    assert_eq!(s.prefix_cache_stats().entries, 1);

    // Turn 2: extends Turn 1's full prompt + output + new user turn.
    let mut p2 = vec![0, 1];
    p2.extend_from_slice(&out1);
    p2.push(1);

    // Ground truth from a completely fresh scheduler with prefix caching disabled.
    let mut fresh = Scheduler::new(&c, 1, 8).unwrap();
    fresh.submit("ref", p2.clone(), 4).unwrap();
    let expected: Vec<u32> = drain(&mut fresh).into_iter().filter_map(|e| e.token).collect();

    // Warm Turn 2 must hit all 4 cached tokens and produce bit-for-bit identical output.
    let cached = s.submit_with_cache("t2", p2, 4).unwrap();
    assert_eq!(cached, 4);
    let actual: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual, expected);

    let stats = s.prefix_cache_stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.cached_tokens_read, 4);
    assert_eq!(stats.entries, 1);

    // Context-limit clamping on prefix-cache hit matches fresh decoder cleanly.
    let f_lim = Fixture::new(6, &[], false);
    let c_lim = f_lim.open();
    let mut s_lim = Scheduler::new(&c_lim, 1, 4).unwrap();
    s_lim.set_prefix_cache_capacity(1);
    assert_eq!(s_lim.submit_with_cache("a", vec![0, 1], 2).unwrap(), 0);
    let out_a: Vec<u32> = drain(&mut s_lim).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out_a.len(), 2); // fed [0, 1, out_a[0]] (3 tokens)
    let p_b = vec![0, 1, out_a[0], out_a[1], 1]; // len 5; context limit 6 -> max 2 outputs
    let mut fresh_lim = Scheduler::new(&c_lim, 1, 4).unwrap();
    fresh_lim.submit("ref", p_b.clone(), 20).unwrap();
    let expected_b: Vec<u32> = drain(&mut fresh_lim).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(s_lim.submit_with_cache("b", p_b, 20).unwrap(), 3);
    let events_b = drain(&mut s_lim);
    assert!(events_b.iter().all(|e| e.error.is_none()));
    let actual_b: Vec<u32> = events_b.into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual_b, expected_b);
    assert_eq!(actual_b.len(), 2);
}

#[test]
fn scheduler_options_enforces_max_model_len_and_concurrency() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::with_options(&c, None, SchedulerOptions {
        max_sequences: 3,
        token_budget: 8,
        lookahead: 0,
        max_model_len: Some(4),
        prefix_cache_entries: 2,
    }).unwrap();
    assert_eq!(s.max_model_len(), 4);
    assert_eq!(s.max_sequences(), 3);
    // Prompt exceeding max_model_len (4) must be rejected.
    assert!(s.submit("too_long", vec![0; 5], 1).is_err());
    // Prompt of length 2 stops at context limit 4 -> 3 output tokens (positions 0..4 processed).
    s.submit("ok", vec![0, 1], 20).unwrap();
    let events = drain(&mut s);
    assert_eq!(events.len(), 3);
    assert!(events.last().unwrap().finished);
    assert!(events.iter().all(|e| e.error.is_none()));
    // Rejects max_model_len above checkpoint's max_position_embeddings.
    assert!(Scheduler::with_options(&c, None, SchedulerOptions {
        max_sequences: 1,
        token_budget: 4,
        lookahead: 0,
        max_model_len: Some(64),
        prefix_cache_entries: 0,
    }).is_err());
}

#[test]
fn scheduler_multi_checkpoint_rollback_preserves_earlier_snapshots_and_cancel_caches() {
    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 16).unwrap();
    s.set_prefix_cache_capacity(2);

    // Turn 1: prompt [0, 1, 0, 1, 1, 0] with semantic checkpoints at 2 (system+tools) and 4 (prior msg).
    let p1 = vec![0, 1, 0, 1, 1, 0];
    let l1 = s.submit_with_checkpoints("t1", p1.clone(), 3, &[2, 4]).unwrap();
    assert_eq!(l1.cached_tokens, 0);
    let _out1: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(s.prefix_cache_stats().entries, 1);

    // Turn 2: mutates token 4 (simulating a stripped image or mutated reminder in the last message,
    // BEFORE prompt_len=6!). Must rewind to checkpoint 4 and match a fresh decoder bit-for-bit.
    let p2 = vec![0, 1, 0, 1, 0, 1, 1];
    let mut fresh2 = Scheduler::new(&c, 1, 16).unwrap();
    fresh2.submit("ref2", p2.clone(), 4).unwrap();
    let expected2: Vec<u32> = drain(&mut fresh2).into_iter().filter_map(|e| e.token).collect();

    let l2 = s.submit_with_checkpoints("t2", p2.clone(), 4, &[2, 4, 6]).unwrap();
    assert_eq!(l2.cached_tokens, 4, "must rewind to semantic checkpoint 4");
    let actual2: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual2, expected2);

    // Turn 3: mutates token 2 (simulating branching / earlier message edit).
    // Checkpoint 2 MUST still have been preserved across Turn 2's rewind!
    let p3 = vec![0, 1, 1, 0, 1];
    let mut fresh3 = Scheduler::new(&c, 1, 16).unwrap();
    fresh3.submit("ref3", p3.clone(), 4).unwrap();
    let expected3: Vec<u32> = drain(&mut fresh3).into_iter().filter_map(|e| e.token).collect();

    let l3 = s.submit_with_checkpoints("t3", p3.clone(), 4, &[2]).unwrap();
    assert_eq!(l3.cached_tokens, 2, "must still reuse preserved system+tools checkpoint 2");
    let actual3: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual3, expected3);

    // Turn 4: stop-sequence cancellation (cancel() mid-generation) MUST preserve warm prefix cache.
    let p4 = vec![0, 1, 1, 0, 1, 0, 0];
    let l4 = s.submit_with_checkpoints("t4", p4.clone(), 10, &[2, 5]).unwrap();
    assert_eq!(l4.cached_tokens, 5);
    // Run 2 ticks (prefill suffix + 1 decode step), then cancel (simulating stop sequence hit).
    let ev_a = s.tick().unwrap();
    assert_eq!(ev_a.len(), 1);
    let tok_a = ev_a[0].token.unwrap();
    let ev_b = s.tick().unwrap();
    assert_eq!(ev_b.len(), 1);
    let _tok_b = ev_b[0].token.unwrap();
    s.cancel("t4").unwrap();
    let _ = drain(&mut s);

    // Turn 5 extends Turn 4's prompt + tok_a (fed before cancellation) -> must hit cache!
    let mut p5 = p4.clone();
    p5.push(tok_a);
    p5.push(1);
    let mut fresh5 = Scheduler::new(&c, 1, 16).unwrap();
    fresh5.submit("ref5", p5.clone(), 3).unwrap();
    let expected5: Vec<u32> = drain(&mut fresh5).into_iter().filter_map(|e| e.token).collect();

    let l5 = s.submit_with_checkpoints("t5", p5, 3, &[2, 5]).unwrap();
    assert_eq!(l5.cached_tokens, p4.len() + 1, "cancelled request must preserve warm prefix state");
    let actual5: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual5, expected5);

    // Turn 6: mutation at token 1 (before earliest checkpoint 2) reports miss_lcp = 1.
    let l6 = s.submit_with_checkpoints("t6", vec![0, 0, 1, 1], 2, &[]).unwrap();
    assert_eq!(l6.cached_tokens, 0);
    assert_eq!(l6.miss_lcp, 1);
    assert!(l6.miss_cached_len >= 5);
    let _ = drain(&mut s);
}

#[test]
fn scheduler_max_model_len_error_reports_exact_limit_and_concurrent_checkpoints_work() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::with_options(&c, None, SchedulerOptions {
        max_sequences: 2,
        token_budget: 16,
        lookahead: 0,
        max_model_len: Some(6),
        prefix_cache_entries: 2,
    }).unwrap();

    // 1. Prompt exceeding max_model_len=6 must report `max_model_len=6`, NOT `max_model_len=7`.
    let err = s.submit("too_long", vec![0; 7], 1).unwrap_err();
    assert!(err.contains("max_model_len=6"), "unexpected error: {err}");
    assert!(!err.contains("max_model_len=7"), "off-by-one reported limit: {err}");

    // Prompt equal to max_model_len=6 succeeds and emits 1 final token.
    s.submit("exact", vec![0, 1, 0, 1, 0, 1], 4).unwrap();
    let exact_ev = drain(&mut s);
    assert_eq!(exact_ev.len(), 1);
    assert!(exact_ev[0].finished && exact_ev[0].error.is_none());

    // 2. Concurrent checkpoint capture: submit a peer alongside a multi-checkpoint request
    // so both are in the same tick (`plan.len() == 2`). The semantic checkpoint at pos 3
    // MUST still be captured and reused on a later rewind!
    let mut s2 = Scheduler::with_options(&c, None, SchedulerOptions {
        max_sequences: 2,
        token_budget: 16,
        lookahead: 0,
        max_model_len: Some(32),
        prefix_cache_entries: 2,
    }).unwrap();
    s2.submit("peer", vec![1, 1], 1).unwrap();
    let p1 = vec![0, 1, 0, 1, 1, 0];
    s2.submit_with_checkpoints("main", p1, 2, &[3]).unwrap();
    let _ = drain(&mut s2);

    // Rewind to checkpoint 3 (mutated at index 3) must hit cached_tokens == 3 and match fresh.
    let p2 = vec![0, 1, 0, 0, 1];
    let mut fresh = Scheduler::new(&c, 1, 16).unwrap();
    fresh.submit("ref", p2.clone(), 3).unwrap();
    let expected: Vec<u32> = drain(&mut fresh).into_iter().filter_map(|e| e.token).collect();

    let lookup = s2.submit_with_checkpoints("t2", p2, 3, &[3]).unwrap();
    assert_eq!(lookup.cached_tokens, 3, "concurrent checkpoint at pos 3 must be captured");
    let actual: Vec<u32> = drain(&mut s2).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual, expected);

    // 3. Extra stop IDs registered via `add_stop_ids` halt generation immediately.
    let mut s3 = Scheduler::new(&c, 1, 8).unwrap();
    s3.add_stop_ids(&[0]);
    s3.submit("stop0", vec![0, 1], 10).unwrap();
    let ev3 = drain(&mut s3);
    assert_eq!(ev3.len(), 1);
    assert_eq!(ev3[0].token, Some(0));
    assert!(ev3[0].finished);
}

// ---------------------------------------------------------------------------
// Persistent SSD prefix cache (zero-RAM tier, cross-restart reuse).
// ---------------------------------------------------------------------------

struct DiskDir(PathBuf);
impl DiskDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!("emlx-sched-disk-{tag}-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = fs::remove_dir_all(&p);
        Self(p)
    }
    fn files(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for sub in fs::read_dir(&self.0).into_iter().flatten().flatten() {
            for f in fs::read_dir(sub.path()).into_iter().flatten().flatten() {
                if f.path().extension().and_then(|e| e.to_str()) == Some("kvcache") {
                    out.push(f.path());
                }
            }
        }
        out
    }
}
impl Drop for DiskDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn disk_scheduler<'a>(c: &'a Checkpoint, dir: &DiskDir, ram_entries: usize) -> Scheduler<'a> {
    let mut s = Scheduler::new(c, 1, 16).unwrap();
    s.set_prefix_cache_capacity(ram_entries);
    s.set_disk_min_tokens(1);
    s.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir.0.clone(), 1 << 30)).unwrap();
    s
}

fn cold(c: &Checkpoint, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let mut s = Scheduler::new(c, 1, 16).unwrap();
    s.submit("ref", prompt.to_vec(), max_new).unwrap();
    let events = drain(&mut s);
    assert!(events.iter().all(|e| e.error.is_none()));
    events.into_iter().filter_map(|e| e.token).collect()
}

#[test]
fn scheduler_ssd_prefix_cache_restores_across_restart_bit_for_bit() {
    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let dir = DiskDir::new("restart");
    let p1 = vec![0, 1, 0, 1, 1, 0];
    // Server #1 (pure SSD mode: zero RAM prefix entries).
    let out1 = {
        let mut s = disk_scheduler(&c, &dir, 0);
        let l = s.submit_with_checkpoints("t1", p1.clone(), 3, &[2]).unwrap();
        assert_eq!(l.cached_tokens, 0);
        let out: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
        assert_eq!(out, cold(&c, &p1, 3));
        s.flush_disk_cache();
        let st = s.prefix_cache_stats();
        assert_eq!(st.entries, 0, "no warm decoder kept in RAM");
        assert_eq!(st.hits, 0);
        assert_eq!(st.misses, 1, "cold miss in SSD-only mode must increment prefix_misses");
        let disk = st.disk.unwrap();
        // system checkpoint (2), prompt end (6) and turn end (8 = prompt + 2 fed outputs).
        assert_eq!(disk.entries, 3, "{disk:?}");
        assert_eq!(disk.misses, 1);
        out
    };
    assert_eq!(dir.files().len(), 3);

    // Server #2: brand-new scheduler + store on the same directory.
    let mut s = disk_scheduler(&c, &dir, 0);
    assert_eq!(s.prefix_cache_stats().disk.unwrap().entries, 3);
    // Turn 2 extends turn 1's full fed history.
    let mut p2 = p1.clone();
    p2.extend_from_slice(&out1[..2]);
    p2.push(1);
    let l2 = s.submit_with_checkpoints("t2", p2.clone(), 4, &[2, 6]).unwrap();
    assert_eq!((l2.cached_tokens, l2.disk_tokens), (8, 8));
    let out2: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out2, cold(&c, &p2, 4), "SSD-restored output must match cold prefill bit-for-bit");

    // Turn 3: previous assistant output stripped (diverges at turn 1's prompt end).
    let mut p3 = p1.clone();
    p3.extend_from_slice(&[if out1[0] == 0 { 1 } else { 0 }, 1, 0]);
    let l3 = s.submit_with_checkpoints("t3", p3.clone(), 3, &[2, 6]).unwrap();
    assert_eq!(l3.disk_tokens, 6);
    let out3: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out3, cold(&c, &p3, 3));

    // Branch: shares only the system checkpoint.
    let p4 = vec![0, 1, 1, 1, 0, 1];
    let l4 = s.submit_with_checkpoints("t4", p4.clone(), 3, &[2]).unwrap();
    assert_eq!(l4.disk_tokens, 2);
    let out4: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out4, cold(&c, &p4, 3));
    let disk = s.prefix_cache_stats().disk.unwrap();
    assert_eq!(disk.hits, 3);
    assert_eq!(disk.tokens_restored, 8 + 6 + 2);
    assert_eq!(disk.corrupt, 0);
}

#[test]
fn scheduler_ssd_prefix_cache_survives_a_change_at_the_end_of_the_tool_list() {
    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let dir = DiskDir::new("inner");
    let p1 = vec![0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1];
    {
        let mut s = disk_scheduler(&c, &dir, 0);
        s.set_disk_interval(4);
        // The system+tools block ends at 14, so the inner save is at 12.
        s.submit_with_checkpoints("t1", p1.clone(), 3, &[14]).unwrap();
        let out: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
        assert_eq!(out, cold(&c, &p1, 3));
        s.flush_disk_cache();
    }

    // The block changes at 13: the save at 14 no longer matches, the one at 12 does.
    let mut s = disk_scheduler(&c, &dir, 0);
    s.set_disk_interval(4);
    let mut p2 = p1.clone();
    p2[13] = 0;
    let l = s.submit_with_checkpoints("t2", p2.clone(), 3, &[14]).unwrap();
    assert_eq!(l.disk_tokens, 12);
    let out: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out, cold(&c, &p2, 3));
}

#[test]
fn scheduler_ssd_prefix_cache_corrupt_files_and_mismatched_runtime_fall_back_to_prefill() {
    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let dir = DiskDir::new("corrupt");
    let p1 = vec![0, 1, 0, 1, 1, 0, 1, 1];
    {
        let mut s = disk_scheduler(&c, &dir, 0);
        s.submit_with_checkpoints("t1", p1.clone(), 2, &[3]).unwrap();
        let _ = drain(&mut s);
        s.flush_disk_cache();
    }
    let files = dir.files();
    assert!(files.len() >= 2);
    // Flip a byte inside every snapshot: header, body or payload.
    for (i, p) in files.iter().enumerate() {
        let mut b = fs::read(p).unwrap();
        let at = match i % 3 { 0 => 20, 1 => 140, _ => b.len() - 3 };
        b[at] ^= 0x10;
        fs::write(p, b).unwrap();
    }
    let mut p2 = p1.clone();
    p2.push(0);
    let mut s = disk_scheduler(&c, &dir, 0);
    let l = s.submit_with_checkpoints("t2", p2.clone(), 3, &[3]).unwrap();
    assert_eq!(l.cached_tokens, 0, "corrupt snapshots must never be restored");
    let events = drain(&mut s);
    assert!(events.iter().all(|e| e.error.is_none()), "corruption must not fail the request");
    let out: Vec<u32> = events.into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out, cold(&c, &p2, 3));
    s.flush_disk_cache();
    for p in &files {
        assert!(!p.exists() || inferrax::kv_store::read_header(p).is_ok(), "corrupt file {p:?} left behind");
    }

    // A different runtime configuration (KV precision / context geometry) never hits.
    let mut c16 = f.open();
    c16.set_kv_cache(inferrax::KvCacheMode::Fp16);
    let mut s16 = disk_scheduler(&c16, &dir, 0);
    let l16 = s16.submit_with_cache("k16", p2.clone(), 2).unwrap();
    assert_eq!(l16, 0);
    let _ = drain(&mut s16);
    let f32ctx = Fixture::new(32, &[], false);
    let c32 = f32ctx.open();
    let mut s32 = disk_scheduler(&c32, &dir, 0);
    assert_eq!(s32.submit_with_cache("ctx", p2, 2).unwrap(), 0);
    let _ = drain(&mut s32);
}

#[test]
fn scheduler_ssd_tier_complements_ram_tier_and_spills_on_eviction() {
    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let dir = DiskDir::new("tiers");
    let mut s = disk_scheduler(&c, &dir, 1);
    s.set_disk_min_gain(1);
    let pa = vec![0, 1, 0, 0, 1];
    s.submit("a", pa.clone(), 2).unwrap();
    let out_a: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    // Hot RAM hit for the immediate continuation (no SSD read).
    let mut pa2 = pa.clone();
    pa2.push(out_a[0]);
    pa2.push(1);
    let l = s.submit_with_checkpoints("a2", pa2.clone(), 2, &[]).unwrap();
    assert_eq!((l.cached_tokens, l.disk_tokens), (6, 0));
    assert_eq!(drain(&mut s).into_iter().filter_map(|e| e.token).collect::<Vec<_>>(), cold(&c, &pa2, 2));
    // An unrelated conversation evicts the single RAM slot (spilled to SSD).
    let pb = vec![1, 1, 1, 0];
    s.submit("b", pb, 2).unwrap();
    let _ = drain(&mut s);
    s.flush_disk_cache();
    assert_eq!(s.prefix_cache_stats().entries, 1);
    // Returning to conversation A is served from SSD.
    let mut pa3 = pa2.clone();
    pa3.push(0);
    let l3 = s.submit_with_checkpoints("a3", pa3.clone(), 2, &[]).unwrap();
    assert!(l3.disk_tokens >= pa.len(), "{l3:?}");
    assert_eq!(drain(&mut s).into_iter().filter_map(|e| e.token).collect::<Vec<_>>(), cold(&c, &pa3, 2));
    // Clearing the disk tier removes every file.
    s.flush_disk_cache();
    let (n, _) = s.clear_disk_cache();
    assert!(n >= 1);
    assert!(dir.files().is_empty());
}

#[test]
fn scheduler_oversized_export_never_bricks_smaller_ssd_snapshots() {
    // Regression test: if one export exceeds the disk cap or writer queue cap,
    // `disk_last_export` must NOT stay poisoned above the limit and permanently
    // disable SSD persistence for all smaller future prompts.
    let f = Fixture::new(64, &[], false);
    let c = f.open();

    // Measure exact file & export size of a short prompt vs a long prompt.
    let short_p = vec![0, 1, 0, 1];
    let long_p: Vec<u32> = (0..40).map(|i| (i % 2) as u32).collect();

    let probe_dir = DiskDir::new("probe");
    let (short_file_len, long_file_len) = {
        let mut s = disk_scheduler(&c, &probe_dir, 0);
        s.submit("short", short_p.clone(), 1).unwrap();
        let _ = drain(&mut s);
        s.flush_disk_cache();
        let sf = probe_dir.files().iter().map(|p| fs::metadata(p).unwrap().len()).max().unwrap();
        s.clear_disk_cache();
        s.submit("long", long_p.clone(), 1).unwrap();
        let _ = drain(&mut s);
        s.flush_disk_cache();
        let lf = probe_dir.files().iter().map(|p| fs::metadata(p).unwrap().len()).max().unwrap();
        (sf, lf)
    };
    assert!(long_file_len > short_file_len, "expected long ({long_file_len}) > short ({short_file_len})");

    // Case A: tight disk cap between short and long snapshot sizes.
    let tight_cap = (short_file_len + long_file_len) / 2;
    let dir_cap = DiskDir::new("tight-cap");
    {
        let mut s = Scheduler::new(&c, 1, 64).unwrap();
        s.set_prefix_cache_capacity(0);
        s.set_disk_min_tokens(1);
        s.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir_cap.0.clone(), tight_cap)).unwrap();

        // 1) Oversized prompt is skipped cleanly.
        s.submit("big", long_p.clone(), 1).unwrap();
        let ev = drain(&mut s);
        assert!(ev.iter().all(|e| e.error.is_none()));
        s.flush_disk_cache();
        let st1 = s.prefix_cache_stats().disk.unwrap();
        assert_eq!(st1.writes, 0, "oversized export must be rejected");
        assert!(st1.write_skips >= 1);

        // 2) Smaller prompt on the SAME scheduler MUST still persist!
        s.submit("small", short_p.clone(), 1).unwrap();
        let ev = drain(&mut s);
        assert!(ev.iter().all(|e| e.error.is_none()));
        s.flush_disk_cache();
        let st2 = s.prefix_cache_stats().disk.unwrap();
        assert!(st2.writes >= 1, "smaller prompt must still persist after an oversized skip: {st2:?}");
    }
    // Verify the smaller prompt hits on restart with bit-exact output.
    {
        let mut s2 = Scheduler::new(&c, 1, 64).unwrap();
        s2.set_prefix_cache_capacity(0);
        s2.set_disk_min_tokens(1);
        s2.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir_cap.0.clone(), tight_cap)).unwrap();
        let mut follow = short_p.clone();
        follow.push(1);
        let l = s2.submit_with_checkpoints("small2", follow.clone(), 2, &[]).unwrap();
        assert_eq!(l.disk_tokens, short_p.len());
        let out: Vec<u32> = drain(&mut s2).into_iter().filter_map(|e| e.token).collect();
        assert_eq!(out, cold(&c, &follow, 2));
    }
}

#[test]
fn scheduler_safetensors_fingerprint_distinguishes_weights_and_mtp() {
    // Regression test: two SafeTensors checkpoints with identical config.json,
    // filenames, tensor names/shapes/offsets, and byte sizes — differing ONLY in
    // weight values — must produce different fingerprints and NEVER cross-hit.
    let f1 = Fixture::with_head(64, &[], false, &[1., 0., 0., 1., -1., -1.]);
    let f2 = Fixture::with_head(64, &[], false, &[0., 1., 1., 0., -1., -1.]);
    assert_eq!(
        fs::metadata(f1.0.join("model.safetensors")).unwrap().len(),
        fs::metadata(f2.0.join("model.safetensors")).unwrap().len()
    );
    let c1 = f1.open();
    let c2 = f2.open();
    assert_ne!(
        c1.kv_fingerprint(64, ""),
        c2.kv_fingerprint(64, ""),
        "SafeTensors checkpoints with different weight bytes must not collide"
    );
    // Identical weights in a different directory path must produce the exact same fingerprint.
    let f1_moved = Fixture::with_head(64, &[], false, &[1., 0., 0., 1., -1., -1.]);
    assert_eq!(
        c1.kv_fingerprint(64, ""),
        f1_moved.open().kv_fingerprint(64, ""),
        "purely content-based fingerprint must survive directory moves/renames"
    );

    let dir = DiskDir::new("weight-fp");
    let prompt = vec![0, 1, 0, 1, 1, 0];
    {
        let mut s1 = disk_scheduler(&c1, &dir, 0);
        s1.submit("m1", prompt.clone(), 2).unwrap();
        let _ = drain(&mut s1);
        s1.flush_disk_cache();
        assert!(s1.prefix_cache_stats().disk.unwrap().entries >= 1);
    }
    let mut follow = prompt.clone();
    follow.push(1);
    {
        let mut s2 = disk_scheduler(&c2, &dir, 0);
        let l = s2.submit_with_checkpoints("m2", follow.clone(), 2, &[]).unwrap();
        assert_eq!(l.cached_tokens, 0, "different weights must NEVER false-hit SSD cache");
        let out: Vec<u32> = drain(&mut s2).into_iter().filter_map(|e| e.token).collect();
        assert_eq!(out, cold(&c2, &follow, 2));
    }

    // Swapping an MTP/DSpark sidecar with the same filename & size (> 24 KiB, differing
    // only in middle payload bytes) must also yield a distinct fingerprint.
    let ink_dir = DiskDir::new("ink-mtp");
    fs::create_dir_all(&ink_dir.0).unwrap();
    fs::write(
        ink_dir.0.join("config.json"),
        json!({"model_type": "inkling2", "mtp_config": {}}).to_string(),
    )
    .unwrap();
    let hdr = json!({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).to_string();
    let mut pad_hdr = hdr;
    while !pad_hdr.len().is_multiple_of(8) {
        pad_hdr.push(' ');
    }
    let mut st_bytes = (pad_hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(pad_hdr.as_bytes());
    st_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    fs::write(ink_dir.0.join("model.safetensors"), &st_bytes).unwrap();

    let mtp_a = DiskDir::new("mtp-a");
    let mtp_b = DiskDir::new("mtp-b");
    fs::create_dir_all(&mtp_a.0).unwrap();
    fs::create_dir_all(&mtp_b.0).unwrap();
    let pa = mtp_a.0.join("mtp.safetensors");
    let pb = mtp_b.0.join("mtp.safetensors");
    let mut buf_a = vec![0x11u8; 65_536];
    let mut buf_b = buf_a.clone();
    buf_b[32_768] ^= 0x80; // single bit flipped at 50% sample window
    buf_a[0] = 0; // avoid accidental huge SafeTensors header len
    buf_b[0] = 0;
    fs::write(&pa, &buf_a).unwrap();
    fs::write(&pb, &buf_b).unwrap();
    // SAFETY: fixture owns its shards and never edits them while mapped.
    let mut ca = unsafe { Checkpoint::open(&ink_dir.0) }.unwrap();
    let mut cb = unsafe { Checkpoint::open(&ink_dir.0) }.unwrap();
    ca.set_mtp_path(&pa, inferrax::quant::QuantFormat::MxFp8).unwrap();
    cb.set_mtp_path(&pb, inferrax::quant::QuantFormat::MxFp8).unwrap();
    assert_ne!(
        ca.kv_fingerprint(64, ""),
        cb.kv_fingerprint(64, ""),
        "MTP sidecars with identical filename/size but different bytes must not collide"
    );
}

#[test]
fn scheduler_qwen4_cross_session_system_prompt_hits_ssd_with_and_without_tools() {
    // Regression test for Qwen4 cross-session caching:
    // Both `[system(long), short_user]` (boundaries = [sys_end, user_end]) AND
    // `[tools(200), system(long), short_user]` (boundaries = [tools_end, sys_end, user_end])
    // must persist `sys_end` to SSD even when `prompt_len - sys_end < 256` (min_gap),
    // so a brand-new session with a different user prompt hits 100% of `sys_end` across restart!
    let f = Fixture::new(4096, &[], false);
    let c = f.open();

    // Case 1: no tools (boundaries = [1200, 1212], prompt_len = 1217).
    // Case 2: with tools (boundaries = [200, 1400, 1412], prompt_len = 1417).
    // Case 3: tiny leading boundary (< disk_min_tokens=64) + long system + short user
    //         (boundaries = [12, 1212, 1224], prompt_len = 1229).
    for (tag, boundaries, sys_end, prompt_len) in [
        ("no-tools", vec![1200usize, 1212], 1200usize, 1217usize),
        ("with-tools", vec![200usize, 1400, 1412], 1400usize, 1417usize),
        ("tiny-lead", vec![12usize, 1212, 1224], 1212usize, 1229usize),
    ] {
        let dir = DiskDir::new(&format!("q4-xsess-{tag}"));
        let sys_prefix: Vec<u32> = (0..sys_end).map(|i| (i % 2) as u32).collect();
        let mut p1 = sys_prefix.clone();
        p1.extend((0..(prompt_len - sys_end)).map(|i| ((i + 1) % 2) as u32));
        let mut p2 = sys_prefix.clone();
        // Completely different user2 turn right after `sys_end`.
        p2.extend((0..(prompt_len - sys_end)).map(|i| (i % 2) as u32));
        assert_ne!(p1[sys_end], p2[sys_end]);

        // Server #1 (SSD-only, default disk_min_tokens=64).
        {
            let mut s1 = Scheduler::new(&c, 1, 2048).unwrap();
            s1.set_prefix_cache_capacity(0);
            s1.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir.0.clone(), 1 << 30)).unwrap();
            let l1 = s1.submit_with_checkpoints("s1", p1, 2, &boundaries).unwrap();
            assert_eq!(l1.cached_tokens, 0);
            let ev = drain(&mut s1);
            assert!(ev.iter().all(|e| e.error.is_none()));
            s1.flush_disk_cache();
        }

        // Server #2 (fresh restart): new user2 session MUST hit `sys_end` from SSD!
        let mut s2 = Scheduler::new(&c, 1, 2048).unwrap();
        s2.set_prefix_cache_capacity(0);
        s2.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir.0.clone(), 1 << 30)).unwrap();
        let l2 = s2.submit_with_checkpoints("s2", p2.clone(), 3, &boundaries).unwrap();
        assert_eq!(
            l2.disk_tokens, sys_end,
            "case `{tag}` must restore full system prompt ({sys_end} tok) from SSD, got {l2:?}"
        );
        let out2: Vec<u32> = drain(&mut s2).into_iter().filter_map(|e| e.token).collect();
        assert_eq!(out2, cold(&c, &p2, 3), "case `{tag}` SSD-restored output must be bit-exact");
    }
}

#[test]
fn scheduler_mid_prefill_cancel_splitting_image_span_never_poisons_ram_or_ssd() {
    use inferrax::vision::{ImageSpan, PromptMultimodal};
    use std::sync::Arc;

    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let dir = DiskDir::new("split-img-cancel");
    let mut s = Scheduler::new(&c, 2, 4).unwrap(); // budget=4 chunks an 8-token prompt at pos 4
    s.set_prefix_cache_capacity(2);
    s.set_disk_min_tokens(1);
    s.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir.0.clone(), 1 << 30)).unwrap();

    // Prompt length 8 with an image spanning positions [2..6): chunk 1 stops at pos 4 (splitting the image!).
    let prompt = vec![0, 1, 1, 1, 1, 1, 0, 1];
    let make_mm = |hash: u64, fill: f32| {
        Arc::new(PromptMultimodal::build(
            prompt.len(),
            vec![ImageSpan {
                start: 2,
                grid_thw: [1, 2, 2],
                n_tokens: 4,
                out_hidden: 2,
                hash,
                embeds: Arc::new(vec![fill; 4 * 2]),
            }],
            1,
            [1, 1, 1],
            false,
            1,
        ))
    };

    let l1 = s.submit_multimodal("img-a", prompt.clone(), 2, &[], Some(make_mm(0xaaaa, 0.5))).unwrap();
    assert_eq!(l1.cached_tokens, 0);
    // Tick 1 prefills tokens [0..4), stopping right in the middle of image span [2..6).
    assert!(s.tick().unwrap().is_empty());
    // Cancel mid-prefill: MUST NOT cache split-image state in RAM or SSD!
    s.cancel("img-a").unwrap();
    let _ = drain(&mut s);
    s.flush_disk_cache();

    let st = s.prefix_cache_stats();
    assert_eq!(st.entries, 0, "split-image mid-prefill cancel must NOT populate RAM prefix cache");
    assert_eq!(st.disk.unwrap().entries, 0, "split-image mid-prefill cancel must NOT populate SSD cache");

    // A follow-up text-only or different-image request with the exact same tokens MUST miss cleanly.
    let l2 = s.submit_multimodal("text-only", prompt.clone(), 2, &[], None).unwrap();
    assert_eq!(l2.cached_tokens, 0);
    let _ = drain(&mut s);
    let mm_b = make_mm(0xbbbb, -0.5);
    let l3 = s.submit_multimodal("img-b", prompt, 2, &[], Some(mm_b)).unwrap();
    assert_eq!(l3.cached_tokens, 0);
    let _ = drain(&mut s);
}

#[test]
fn scheduler_ssd_multimodal_image_isolation_and_entries_0_1_4_cc4() {
    use inferrax::vision::{ImageSpan, PromptMultimodal};
    use std::sync::Arc;

    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let dir = DiskDir::new("mm-ssd-iso");

    // 1. Multimodal ImageSpanKey isolation on SSD hits across restart.
    let p1 = vec![0, 1, 1, 1, 0, 1];
    let make_mm = |len: usize, hash: u64, fill: f32| {
        Arc::new(PromptMultimodal::build(
            len,
            vec![ImageSpan {
                start: 2,
                grid_thw: [1, 1, 2],
                n_tokens: 2,
                out_hidden: 2,
                hash,
                embeds: Arc::new(vec![fill; 2 * 2]),
            }],
            1,
            [1, 1, 1],
            false,
            1,
        ))
    };
    {
        let mut s = disk_scheduler(&c, &dir, 0);
        s.submit_multimodal("img1", p1.clone(), 2, &[], Some(make_mm(p1.len(), 0x1111, 0.25))).unwrap();
        let _ = drain(&mut s);
        s.flush_disk_cache();
        assert!(s.prefix_cache_stats().disk.unwrap().entries >= 1);
    }
    let mut p2 = p1.clone();
    p2.push(0);
    {
        let mut s = disk_scheduler(&c, &dir, 0);
        // Different image hash at identical token positions MUST NEVER hit SSD!
        let l_diff = s.submit_multimodal("diff", p2.clone(), 2, &[], Some(make_mm(p2.len(), 0x2222, -0.25))).unwrap();
        assert_eq!(l_diff.disk_tokens, 0, "different image at same token positions must never hit SSD");
        let _ = drain(&mut s);

        // Text-only prompt with identical token IDs MUST NEVER hit SSD!
        let l_txt = s.submit_multimodal("txt", p2.clone(), 2, &[], None).unwrap();
        assert_eq!(l_txt.disk_tokens, 0, "text-only prompt must never hit multimodal SSD snapshot");
        let _ = drain(&mut s);

        // Exact matching image hash HITS SSD cleanly!
        let l_same = s.submit_multimodal("same", p2.clone(), 2, &[], Some(make_mm(p2.len(), 0x1111, 0.25))).unwrap();
        assert_eq!(l_same.disk_tokens, p1.len(), "matching image span must hit SSD across restart");
        let _ = drain(&mut s);
    }

    // 2. Verify `--prefix-cache-entries 0`, `1`, and `4` + `--cc 4` concurrent warm SSD restore.
    let dir_cc = DiskDir::new("cc4-tiers");
    let shared_sys = vec![0, 1, 0, 1, 1, 0, 0, 1];
    {
        let mut s = disk_scheduler(&c, &dir_cc, 0);
        let mut seed = shared_sys.clone();
        seed.extend([2, 2]);
        s.submit_with_checkpoints("seed", seed, 2, &[shared_sys.len()]).unwrap();
        let _ = drain(&mut s);
        s.flush_disk_cache();
    }
    for ram_entries in [0usize, 1, 4] {
        let mut s = Scheduler::with_options(&c, None, SchedulerOptions {
            max_sequences: 4,
            token_budget: 64,
            lookahead: 0,
            max_model_len: Some(64),
            prefix_cache_entries: ram_entries,
        }).unwrap();
        s.set_disk_min_tokens(1);
        s.open_disk_cache(inferrax::kv_store::KvStoreConfig::new(dir_cc.0.clone(), 1 << 30)).unwrap();

        let suffixes: [[u32; 3]; 4] = [[0, 0, 1], [0, 1, 0], [1, 0, 1], [1, 1, 0]];
        let prompts: Vec<Vec<u32>> = suffixes
            .iter()
            .map(|suf| {
                let mut p = shared_sys.clone();
                p.extend_from_slice(suf);
                p
            })
            .collect();
        for (i, p) in prompts.iter().enumerate() {
            let l = s.submit_with_checkpoints(&format!("r{i}"), p.clone(), 3, &[shared_sys.len()]).unwrap();
            assert_eq!(
                l.disk_tokens,
                shared_sys.len(),
                "ram_entries={ram_entries} req={i} must restore shared prefix from SSD"
            );
        }
        let events = drain(&mut s);
        assert!(events.iter().all(|e| e.error.is_none()));
        for (i, p) in prompts.iter().enumerate() {
            let actual: Vec<u32> = events
                .iter()
                .filter(|e| e.id == format!("r{i}"))
                .filter_map(|e| e.token)
                .collect();
            assert_eq!(actual, cold(&c, p, 3), "ram_entries={ram_entries} req={i} parity mismatch");
        }
    }
}
