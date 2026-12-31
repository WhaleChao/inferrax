//! Checks shared by the model test suites.

use inferrax::{GenerationControls, SamplingParams, scheduler::Scheduler};
use std::collections::BTreeSet;

/// A seeded request must produce the same tokens with and without drafting, and
/// drafts must be both accepted and rejected along the way. `scheduler(true)`
/// builds a scheduler that drafts, `scheduler(false)` one that does not.
///
/// Quantized kernels round differently for one row than for several (scores move
/// by under 0.01), which can swap nearly tied tokens. Pass `exact = false` for
/// those: a few outputs may then differ, but wrong state would change most.
pub fn assert_drafting_keeps_samples<'a>(
    tag: &str,
    exact: bool,
    prompts: &[Vec<u32>],
    max_new: usize,
    mut scheduler: impl FnMut(bool) -> Scheduler<'a>,
) {
    let (mut verified, mut accepted) = (0, 0);
    let (mut outputs, mut changed) = (0, 0);
    let mut distinct = BTreeSet::new();
    // With one candidate left, sampled drafting must reproduce greedy drafting.
    let top1 = SamplingParams { temperature: 1.0, top_k: 1, seed: Some(0), ..SamplingParams::GREEDY };
    let top1 = GenerationControls { sampling: top1, ..Default::default() };
    let sampled = run(&mut scheduler(true), prompts, max_new, &top1);
    let greedy = run(&mut scheduler(true), prompts, max_new, &GenerationControls::default());
    assert_eq!(sampled, greedy, "{tag}: top-1 sampling differs from greedy");
    // Full scores, a top-k small enough for the GPU, and Muse's own default.
    for (temperature, top_k) in [(0.3, 0), (1.0, 20), (1.0, 64)] {
        for seed in 0..8 {
            let sampling = SamplingParams { temperature, top_k, top_p: 0.95, seed: Some(seed), ..SamplingParams::GREEDY };
            let controls = GenerationControls { sampling, ..Default::default() };
            let mut plain = scheduler(false);
            let expected = run(&mut plain, prompts, max_new, &controls);
            assert_eq!(plain.draft_stats().verified, 0, "{tag}: the reference must not draft");
            let mut drafting = scheduler(true);
            let got = run(&mut drafting, prompts, max_new, &controls);
            if exact {
                assert_eq!(got, expected, "{tag}: drafting changed seed {seed}, temperature {temperature}, top_k {top_k}");
            } else {
                outputs += expected.len();
                changed += got.iter().zip(&expected).filter(|(a, b)| a != b).count();
            }
            verified += drafting.draft_stats().verified;
            accepted += drafting.draft_stats().accepted;
            distinct.insert(expected);
        }
    }
    assert!(changed * 6 <= outputs, "{tag}: drafting changed {changed} of {outputs} outputs");
    assert!(distinct.len() > 1, "{tag}: sampling must vary with the seed");
    assert!(accepted > 0 && verified > accepted, "{tag}: both outcomes must occur: {accepted}/{verified}");
}

fn run(s: &mut Scheduler<'_>, prompts: &[Vec<u32>], max_new: usize, controls: &GenerationControls) -> Vec<Vec<u32>> {
    for (i, p) in prompts.iter().enumerate() {
        s.submit_with_controls(&i.to_string(), p.clone(), max_new, &[], None, controls.clone()).unwrap();
    }
    let mut out = vec![Vec::new(); prompts.len()];
    while !s.is_empty() {
        for e in s.tick().unwrap() {
            assert!(e.error.is_none(), "{e:?}");
            if let Some(token) = e.token {
                out[e.id.parse::<usize>().unwrap()].push(token);
            }
        }
    }
    out
}
