//! Per-request token selection: temperature/top-k/top-p/min-p sampling and
//! restriction of generated tool names to the tools a request declares.

use crate::greedy_token;
use serde_json::Value;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::Arc;

/// Sampling settings of one request. `temperature == 0` is greedy selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    /// Smallest probability mass kept, most likely tokens first (`1` disables).
    pub top_p: f32,
    /// Number of most likely tokens kept (`0` disables).
    pub top_k: usize,
    /// Minimum probability relative to the most likely token (`0` disables).
    pub min_p: f32,
    /// Fixed seed for repeatable sampling; `None` draws a fresh one per request.
    pub seed: Option<u64>,
}

impl SamplingParams {
    pub const GREEDY: Self = Self { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, seed: None };

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        if !self.temperature.is_finite() || self.temperature < 0.0 || !unit(self.top_p) || !unit(self.min_p) {
            return Err("invalid sampling parameters".into());
        }
        Ok(())
    }

    /// Defaults published in a model's `generation_config.json`. Greedy when the
    /// model publishes none or sets `do_sample: false`.
    pub fn from_generation_config(cfg: &Value) -> Self {
        let num = |key: &str| cfg.get(key).and_then(Value::as_f64).filter(|v| v.is_finite() && *v >= 0.0);
        let (temperature, top_p) = (num("temperature"), num("top_p"));
        let top_k = cfg.get("top_k").and_then(Value::as_u64);
        let min_p = num("min_p");
        let published = temperature.is_some() || top_p.is_some() || top_k.is_some() || min_p.is_some();
        if !cfg.get("do_sample").and_then(Value::as_bool).unwrap_or(published) {
            return Self::GREEDY;
        }
        Self {
            temperature: temperature.unwrap_or(1.0) as f32,
            top_p: top_p.map_or(1.0, |v| v.min(1.0)) as f32,
            top_k: top_k.map_or(0, |v| usize::try_from(v).unwrap_or(0)),
            min_p: min_p.map_or(0.0, |v| v.min(1.0)) as f32,
            seed: None,
        }
    }

    /// Settings of an OpenAI or Anthropic request body. Absent or `null` fields
    /// keep `defaults`; invalid values are an error for the client.
    pub fn from_request(body: &Value, defaults: &Self) -> Result<Self, String> {
        let field = |key: &str| body.get(key).filter(|v| !v.is_null());
        let num = |key: &str, max: f64, default: f32| match field(key) {
            None => Ok(default),
            Some(v) => v
                .as_f64()
                .filter(|v| (0.0..=max).contains(v))
                .map(|v| v as f32)
                .ok_or_else(|| format!("'{key}' must be a number between 0 and {max}")),
        };
        let top_k = match field("top_k") {
            None => defaults.top_k,
            // vLLM-style clients send -1 for "no limit".
            Some(v) if v.as_i64() == Some(-1) => 0,
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("'top_k' must be a nonnegative integer, or -1 to disable it")?,
        };
        let seed = match field("seed") {
            None => defaults.seed,
            Some(v) => Some(
                v.as_u64()
                    .or_else(|| v.as_i64().map(|n| n as u64))
                    .ok_or("'seed' must be an integer")?,
            ),
        };
        Ok(Self {
            temperature: num("temperature", 100.0, defaults.temperature)?,
            top_p: num("top_p", 1.0, defaults.top_p)?,
            top_k,
            min_p: num("min_p", 1.0, defaults.min_p)?,
            seed,
        })
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::GREEDY
    }
}

/// Control tokens around a tool call.
#[derive(Clone, Copy, Debug)]
pub struct ToolCallMarkers {
    pub open: u32,
    pub close: Option<u32>,
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
}

/// Token automaton of every permitted text between a tool-call marker and the end
/// of the function name. Immutable, so requests with the same tools can share it.
#[derive(Debug)]
pub struct ToolNameGrammar {
    markers: ToolCallMarkers,
    /// `(token, next node)` edges. Node 0 is the start of the call body.
    nodes: Vec<Vec<(u32, u32)>>,
}

const NAME_DONE: u32 = u32::MAX;
/// Longest single token considered inside a tool name, in characters.
const MAX_PIECE_CHARS: usize = 32;

impl ToolNameGrammar {
    /// `headers` holds the complete text following the marker for each tool, e.g.
    /// `"\n<function=ReadFile>"`; no header may be a prefix of another. `token_of`
    /// maps text to the single token decoding to exactly that text. Returns `None`
    /// when some header cannot be spelled with those tokens.
    pub fn build(
        markers: ToolCallMarkers,
        headers: &[String],
        mut token_of: impl FnMut(&str) -> Option<u32>,
    ) -> Option<Self> {
        if headers.is_empty() || headers.iter().any(String::is_empty) {
            return None;
        }
        let mut index: HashMap<&str, usize> = HashMap::from([("", 0)]);
        let mut texts: Vec<&str> = vec![""];
        let mut edges: Vec<Vec<(u32, usize)>> = vec![Vec::new()];
        let mut done = vec![false];
        let mut pieces: HashMap<&str, Option<u32>> = HashMap::new();
        for header in headers {
            let cuts: Vec<usize> = header.char_indices().map(|(i, _)| i).chain([header.len()]).collect();
            for (n, &end) in cuts.iter().enumerate().skip(1) {
                let text = &header[..end];
                if index.contains_key(text) {
                    continue;
                }
                let node = texts.len();
                index.insert(text, node);
                texts.push(text);
                edges.push(Vec::new());
                done.push(end == header.len());
                for &start in &cuts[n.saturating_sub(MAX_PIECE_CHARS)..n] {
                    let piece = &header[start..end];
                    if let Some(token) = *pieces.entry(piece).or_insert_with(|| token_of(piece)) {
                        edges[index[&header[..start]]].push((token, node));
                    }
                }
            }
        }
        // Drop edges into text no token sequence can finish. Longer texts first, so
        // every target is settled before the nodes leading to it.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_unstable_by_key(|&n| std::cmp::Reverse(texts[n].len()));
        let mut viable = done.clone();
        for n in order {
            edges[n].retain(|&(_, next)| viable[next]);
            viable[n] = done[n] || !edges[n].is_empty();
        }
        if headers.iter().any(|h| !reachable(&edges, index[h.as_str()])) {
            return None;
        }
        let nodes = edges
            .into_iter()
            .map(|e| e.into_iter().map(|(t, n)| (t, if done[n] { NAME_DONE } else { n as u32 })).collect())
            .collect();
        Some(Self { markers, nodes })
    }
}

fn reachable(edges: &[Vec<(u32, usize)>], target: usize) -> bool {
    let mut seen = vec![false; edges.len()];
    let mut stack = vec![0usize];
    while let Some(n) = stack.pop() {
        if n == target {
            return true;
        }
        if !std::mem::replace(&mut seen[n], true) {
            stack.extend(edges[n].iter().map(|&(_, next)| next));
        }
    }
    false
}

/// How a request picks its tokens.
#[derive(Clone, Debug, Default)]
pub struct GenerationControls {
    pub sampling: SamplingParams,
    pub tool_names: Option<Arc<ToolNameGrammar>>,
    /// The prompt ends inside an open reasoning block.
    pub starts_in_reasoning: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallState {
    Reasoning,
    Text,
    Name(u32),
    /// Past the function name, until the closing marker.
    Body,
}

/// One SIMD lane per retained candidate in the last Metal merge.
pub(crate) const MAX_TOP_K: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Candidate {
    pub id: u32,
    pub logit: f32,
}

/// A vocabulary projection, not a draw. Speculation consumes only the rows it visits.
pub(crate) enum HeadRow {
    Greedy(u32),
    TopK(Vec<Candidate>, usize),
    Logits(Vec<f32>),
}

impl HeadRow {
    pub(crate) fn pick(&self, selector: Option<&mut TokenSelector>) -> Result<u32, String> {
        let selector = selector.filter(|s| s.needs_logits());
        match (self, selector) {
            (Self::Greedy(id), None) => Ok(*id),
            (Self::Greedy(_), Some(_)) => Err("missing sampling logits".into()),
            (Self::Logits(row), Some(s)) => s.pick(row),
            (Self::Logits(row), None) => greedy_token(row),
            (Self::TopK(row, vocab), selector) => {
                if row.is_empty() || row.iter().any(|c| c.id as usize >= *vocab || !c.logit.is_finite()) {
                    return Err("non-finite logit or invalid top-k token".into());
                }
                // Mixed batches share the largest requested k. The first entry is
                // also the exact argmax, and smaller requests use a sorted prefix.
                let Some(s) = selector else { return Ok(row[0].id) };
                let k = s.gpu_k().ok_or("full logits required for sampling")?.min(*vocab);
                let top = row.get(..k).ok_or("incomplete top-k output")?;
                let unit = s.next_unit();
                draw(&s.params, top.iter().map(|c| (c.id, c.logit)).collect(), unit)
            }
        }
    }
}

/// Target choices for the rows of one verification pass: the GPU argmax, or a
/// draw from that row's scores. `logits` may be empty when nothing is sampled.
pub(crate) struct Window<'a> {
    pub greedy: &'a [u32],
    pub logits: &'a [f32],
    /// Elements between rows; only the first `vocab` of each are real tokens.
    pub stride: usize,
    pub vocab: usize,
}

impl Window<'_> {
    pub(crate) fn pick(&self, row: usize, selector: Option<&mut TokenSelector>) -> Result<u32, String> {
        match selector.filter(|s| s.needs_logits()) {
            Some(s) => {
                let start = row * self.stride;
                s.pick(self.logits.get(start..start + self.vocab).ok_or("missing sampling logits")?)
            }
            None => self.greedy.get(row).copied().ok_or_else(|| "missing verified token".into()),
        }
    }

    /// Verify a linear draft whose `tokens[i]` was scored in row `first + i`.
    /// Returns the kept drafts plus one token. A draft is kept only if it equals
    /// the token chosen from the model's own scores.
    pub(crate) fn linear(
        &self,
        first: usize,
        tokens: &[u32],
        mut selector: Option<&mut TokenSelector>,
    ) -> Result<Vec<u32>, String> {
        let mut ids = Vec::with_capacity(tokens.len());
        for i in 0..tokens.len() {
            let id = self.pick(first + i, selector.as_deref_mut())?;
            ids.push(id);
            if tokens.get(i + 1) != Some(&id) {
                break;
            }
        }
        Ok(ids)
    }
}

/// Live selection state of one running request.
#[derive(Clone, Debug)]
pub(crate) struct TokenSelector {
    params: SamplingParams,
    rng: u64,
    guard: Option<(Arc<ToolNameGrammar>, CallState)>,
}

impl TokenSelector {
    /// `None` when plain greedy selection is enough.
    pub(crate) fn new(controls: &GenerationControls) -> Option<Self> {
        if controls.sampling.is_greedy() && controls.tool_names.is_none() {
            return None;
        }
        let start = if controls.starts_in_reasoning { CallState::Reasoning } else { CallState::Text };
        Some(Self {
            params: controls.sampling,
            rng: controls.sampling.seed.unwrap_or_else(|| RandomState::new().build_hasher().finish()),
            guard: controls.tool_names.as_ref().map(|g| (Arc::clone(g), start)),
        })
    }

    pub(crate) fn is_greedy(&self) -> bool {
        self.params.is_greedy()
    }

    pub(crate) fn in_tool_name(&self) -> bool {
        matches!(self.guard, Some((_, CallState::Name(_))))
    }

    /// Whether the next token needs vocabulary logits instead of the GPU argmax.
    pub(crate) fn needs_logits(&self) -> bool {
        !self.is_greedy() || self.in_tool_name()
    }

    /// Tool-name edges need not be in any unrestricted shortlist.
    pub(crate) fn gpu_k(&self) -> Option<usize> {
        let k = self.params.top_k;
        (!self.is_greedy() && !self.in_tool_name() && (1..=MAX_TOP_K).contains(&k)).then_some(k)
    }

    /// The token opening a tool call, if names are restricted. Drafts must stop
    /// before it: the token after it needs a restricted choice.
    pub(crate) fn tool_open(&self) -> Option<u32> {
        self.guard.as_ref().map(|(g, _)| g.markers.open)
    }

    /// Record emitted tokens, however they were chosen. Call once per token.
    pub(crate) fn observe(&mut self, tokens: &[u32]) {
        let Some((grammar, state)) = &mut self.guard else { return };
        let m = grammar.markers;
        for &token in tokens {
            *state = match *state {
                CallState::Reasoning if Some(token) == m.think_close => CallState::Text,
                CallState::Text if token == m.open => CallState::Name(0),
                CallState::Text if Some(token) == m.think_open => CallState::Reasoning,
                CallState::Name(n) => match grammar.nodes[n as usize].iter().find(|e| e.0 == token) {
                    Some(&(_, next)) if next != NAME_DONE => CallState::Name(next),
                    _ => CallState::Body,
                },
                CallState::Body if Some(token) == m.close => CallState::Text,
                // Formats without a closing marker chain calls by reopening.
                CallState::Body if m.close.is_none() && token == m.open => CallState::Name(0),
                same => same,
            };
        }
    }

    /// Choose the next token from its logits. The caller records it with `observe`.
    pub(crate) fn pick(&mut self, logits: &[f32]) -> Result<u32, String> {
        if !crate::linear::all_finite(logits) {
            return Err("non-finite logit".into());
        }
        // Inside a tool name an empty choice is an error, never a free choice.
        let allowed: Option<Vec<(u32, f32)>> = match &self.guard {
            Some((g, CallState::Name(n))) => Some(
                g.nodes[*n as usize]
                    .iter()
                    .filter_map(|&(id, _)| logits.get(id as usize).map(|&x| (id, x)))
                    .collect(),
            ),
            _ => None,
        };
        if self.is_greedy() {
            return match allowed {
                None => greedy_token(logits),
                Some(allowed) => allowed
                    .into_iter()
                    .reduce(|a, b| if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) { b } else { a })
                    .map(|c| c.0)
                    .ok_or_else(|| "no permitted tool-name token".into()),
            };
        }
        let unit = self.next_unit();
        draw(&self.params, allowed.unwrap_or_else(|| candidates(&self.params, logits)), unit)
    }

    /// Verify a draft window: `logits[i]` follows `tokens[i]`. A draft is kept only
    /// if it equals the token chosen from the model's own logits, so speculation
    /// never changes the output distribution. Returns the kept drafts plus one token.
    /// Drafts never contain `tool_open`, so no position here is inside a tool name.
    pub(crate) fn pick_window(&mut self, logits: &[HeadRow], tokens: &[u32]) -> Result<Vec<u32>, String> {
        let mut ids = Vec::with_capacity(logits.len());
        for (i, row) in logits.iter().enumerate() {
            let id = row.pick(Some(self))?;
            ids.push(id);
            if tokens.get(i + 1) != Some(&id) {
                break;
            }
        }
        Ok(ids)
    }

    /// SplitMix64, as a uniform value in `[0, 1)`.
    fn next_unit(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn by_logit_desc(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    // Rows have already passed the finite check. Both signed zeros tie.
    b.1.partial_cmp(&a.1).expect("finite logits").then(a.0.cmp(&b.0))
}

/// Reduce a whole vocabulary to the tokens that can still be drawn.
fn candidates(p: &SamplingParams, logits: &[f32]) -> Vec<(u32, f32)> {
    if p.top_k >= logits.len() && p.top_k <= MAX_TOP_K {
        return logits.iter().enumerate().map(|(id, &x)| (id as u32, x)).collect();
    }
    if p.top_k > 0 && p.top_k < logits.len() {
        let cap = p.top_k.saturating_mul(4).max(64);
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(cap.min(logits.len()));
        let mut floor = f32::NEG_INFINITY;
        for (id, &x) in logits.iter().enumerate() {
            if x > floor {
                top.push((id as u32, x));
                if top.len() == cap {
                    top.select_nth_unstable_by(p.top_k - 1, by_logit_desc);
                    top.truncate(p.top_k);
                    floor = top[p.top_k - 1].1;
                }
            }
        }
        return top;
    }
    // Weights below e^-40 of the best token vanish in the total even summed over
    // a full vocabulary, so skip them.
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = max - 40.0 * p.temperature;
    logits.iter().enumerate().filter(|(_, x)| **x >= floor).map(|(id, &x)| (id as u32, x)).collect()
}

/// Temperature, then top-k, min-p and top-p, then one draw at `unit` in `[0, 1)`.
fn draw(p: &SamplingParams, mut c: Vec<(u32, f32)>, unit: f64) -> Result<u32, String> {
    if p.top_k > 0 && c.len() > p.top_k {
        c.select_nth_unstable_by(p.top_k - 1, by_logit_desc);
        c.truncate(p.top_k);
    }
    // Canonicalize before summing the nucleus mass as well as drawing: neither
    // selection partition order nor GPU list order may affect a seeded request.
    let bounded = (1..=MAX_TOP_K).contains(&p.top_k);
    if bounded { c.sort_unstable_by(by_logit_desc); }
    let max = c.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let weight = |x: &(u32, f32)| (f64::from(x.1 - max) / f64::from(p.temperature)).exp();
    if p.min_p > 0.0 {
        c.retain(|x| weight(x) >= f64::from(p.min_p));
    }
    if p.top_p < 1.0 {
        // The kept mass almost always sits in the first few hundred tokens; avoid
        // sorting a whole vocabulary unless it does not.
        const HEAD: usize = 512;
        let target = f64::from(p.top_p) * c.iter().map(weight).sum::<f64>();
        if c.len() > HEAD {
            c.select_nth_unstable_by(HEAD - 1, by_logit_desc);
            if c[..HEAD].iter().map(weight).sum::<f64>() >= target {
                c.truncate(HEAD);
            }
        }
        if !bounded { c.sort_unstable_by(by_logit_desc); }
        let mut mass = 0.0;
        let keep = c.iter().position(|x| {
            mass += weight(x);
            mass >= target
        });
        c.truncate(keep.map_or(c.len(), |i| i + 1));
    }
    let mut left = unit * c.iter().map(weight).sum::<f64>();
    for x in &c {
        left -= weight(x);
        if left < 0.0 {
            return Ok(x.0);
        }
    }
    c.last().map(|x| x.0).ok_or_else(|| "no token left to sample".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn selector(sampling: SamplingParams) -> TokenSelector {
        TokenSelector::new(&GenerationControls { sampling, ..Default::default() }).unwrap()
    }

    fn sampled(temperature: f32) -> SamplingParams {
        SamplingParams { temperature, seed: Some(7), ..SamplingParams::GREEDY }
    }

    fn counts(p: SamplingParams, logits: &[f32], n: usize) -> Vec<f64> {
        let mut s = selector(p);
        let mut c = vec![0.0; logits.len()];
        for _ in 0..n {
            c[s.pick(logits).unwrap() as usize] += 1.0 / n as f64;
        }
        c
    }

    #[test]
    fn sampling_matches_softmax_and_honors_every_filter() {
        // Probabilities 0.5, 0.25, 0.125, 0.125.
        let logits = [0.5f32.ln(), 0.25f32.ln(), 0.125f32.ln(), 0.125f32.ln()];
        let c = counts(sampled(1.0), &logits, 40_000);
        for (got, want) in c.iter().zip([0.5, 0.25, 0.125, 0.125]) {
            assert!((got - want).abs() < 0.015, "{c:?}");
        }
        // T = 0.5 squares the odds: 16 : 4 : 1 : 1.
        let c = counts(sampled(0.5), &logits, 40_000);
        assert!((c[0] - 16.0 / 22.0).abs() < 0.015, "{c:?}");

        let c = counts(SamplingParams { top_k: 2, ..sampled(1.0) }, &logits, 20_000);
        assert!(c[2] == 0.0 && c[3] == 0.0 && (c[0] - 2.0 / 3.0).abs() < 0.02, "{c:?}");
        let c = counts(SamplingParams { top_p: 0.6, ..sampled(1.0) }, &logits, 20_000);
        assert!(c[1] > 0.0 && c[2] == 0.0 && c[3] == 0.0, "{c:?}");
        let c = counts(SamplingParams { min_p: 0.3, ..sampled(1.0) }, &logits, 20_000);
        assert!(c[1] > 0.0 && c[2] == 0.0 && c[3] == 0.0, "{c:?}");
        let c = counts(SamplingParams { top_p: 0.0, ..sampled(1.0) }, &logits, 100);
        assert_eq!(c[0].round(), 1.0);
    }

    #[test]
    fn large_vocabulary_filters_agree_with_a_full_sort() {
        let logits: Vec<f32> = (0..5000u32).map(|i| (i.wrapping_mul(2_654_435_761) % 1000) as f32 / 100.0).collect();
        let mut order: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
        order.sort_by(by_logit_desc);
        let p = SamplingParams { top_k: 20, ..sampled(1.0) };
        let mut top = candidates(&p, &logits);
        top.sort_by(by_logit_desc);
        assert_eq!(&top[..20], &order[..20]);
        // A nucleus wider than the presorted head must not be cut short.
        let wide = SamplingParams { top_p: 0.99, ..sampled(50.0) };
        let last = draw(&wide, candidates(&wide, &logits), 1.0 - 1e-12).unwrap();
        assert!(order.iter().position(|x| x.0 == last).unwrap() > 4000);
    }

    #[test]
    fn seeds_repeat_and_bad_logits_fail() {
        let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32 * 0.1).collect();
        let run = |seed| {
            let mut s = selector(SamplingParams { seed: Some(seed), ..sampled(1.0) });
            (0..20).map(|_| s.pick(&logits).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
        assert!(selector(sampled(1.0)).pick(&[0.0, f32::NAN]).is_err());
    }

    #[test]
    fn model_defaults_and_request_overrides() {
        let qwen = json!({"do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95});
        let d = SamplingParams::from_generation_config(&qwen);
        assert_eq!((d.temperature, d.top_k, d.top_p), (1.0, 20, 0.95));
        assert!(SamplingParams::from_generation_config(&json!({"eos_token_id": 4})).is_greedy());
        assert!(SamplingParams::from_generation_config(&Value::Null).is_greedy());
        assert!(SamplingParams::from_generation_config(&json!({"do_sample": false, "temperature": 1.0})).is_greedy());

        assert_eq!(SamplingParams::from_request(&json!({"temperature": null}), &d).unwrap(), d);
        let r = SamplingParams::from_request(&json!({"temperature": 0, "top_k": -1, "seed": -3}), &d).unwrap();
        assert!(r.is_greedy() && r.top_k == 0 && r.seed == Some(-3i64 as u64) && r.top_p == 0.95);
        for bad in [
            json!({"temperature": -1}),
            json!({"temperature": "hot"}),
            json!({"top_p": 1.5}),
            json!({"top_k": -2}),
            json!({"min_p": 2}),
            json!({"seed": 0.5}),
        ] {
            assert!(SamplingParams::from_request(&bad, &d).is_err(), "{bad}");
        }
    }

    // Token IDs of a toy vocabulary: single characters plus a few merged pieces.
    const PIECES: [&str; 5] = ["\n<function=", "Read", "File", "=", "Tool"];
    const OPEN: u32 = 200;
    const CLOSE: u32 = 201;
    const THINK_CLOSE: u32 = 202;

    fn token_of(text: &str) -> Option<u32> {
        if let Some(i) = PIECES.iter().position(|p| *p == text) {
            return Some(150 + i as u32);
        }
        let mut chars = text.chars();
        let c = chars.next()?;
        (chars.next().is_none() && c.is_ascii()).then_some(c as u32)
    }

    fn text_of(id: u32) -> String {
        if id >= 150 { PIECES[id as usize - 150].to_owned() } else { char::from(id as u8).to_string() }
    }

    fn grammar(names: &[&str]) -> Arc<ToolNameGrammar> {
        let markers = ToolCallMarkers { open: OPEN, close: Some(CLOSE), think_open: None, think_close: Some(THINK_CLOSE) };
        let headers: Vec<String> = names.iter().map(|n| format!("\n<function={n}>")).collect();
        Arc::new(ToolNameGrammar::build(markers, &headers, token_of).unwrap())
    }

    fn call_header(names: &[&str], sampling: SamplingParams, logits: &[f32]) -> String {
        let mut s = TokenSelector::new(&GenerationControls {
            sampling,
            tool_names: Some(grammar(names)),
            starts_in_reasoning: false,
        })
        .unwrap();
        s.observe(&[OPEN]);
        let mut text = String::new();
        while s.in_tool_name() {
            let token = s.pick(logits).unwrap();
            s.observe(&[token]);
            text.push_str(&text_of(token));
            assert!(text.len() < 100, "{text}");
        }
        text
    }

    #[test]
    fn unlisted_tool_names_cannot_be_generated() {
        // The model wants "Read>" at every step, as in the reported failure.
        let mut logits = vec![0.0f32; 256];
        logits[151] = 20.0; // "Read"
        logits['>' as usize] = 19.0;
        assert_eq!(call_header(&["GlobTool", "ReadFile"], SamplingParams::GREEDY, &logits), "\n<function=ReadFile>");
        // "Read" stays available when the request really declares it.
        assert_eq!(call_header(&["Read", "ReadFile"], SamplingParams::GREEDY, &logits), "\n<function=Read>");
        // Uniform high-temperature sampling still produces only declared names.
        let flat = vec![0.0f32; 256];
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..200 {
            let p = SamplingParams { temperature: 5.0, seed: Some(seed), ..SamplingParams::GREEDY };
            seen.insert(call_header(&["ReadFile", "GlobTool", "a-b.c"], p, &flat));
        }
        let want = ["\n<function=GlobTool>", "\n<function=ReadFile>", "\n<function=a-b.c>"];
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), want);
    }

    #[test]
    fn restriction_applies_only_to_real_tool_calls() {
        let mut s = TokenSelector::new(&GenerationControls {
            sampling: SamplingParams::GREEDY,
            tool_names: Some(grammar(&["ReadFile"])),
            starts_in_reasoning: true,
        })
        .unwrap();
        assert!(!s.needs_logits());
        s.observe(&[OPEN]);
        assert!(!s.in_tool_name(), "a marker inside reasoning is not a call");
        s.observe(&[THINK_CLOSE, 65, OPEN]);
        assert!(s.needs_logits());
        s.observe(&[150, 151, 152, '>' as u32]);
        assert!(!s.needs_logits(), "arguments are unrestricted");
        s.observe(&[OPEN]);
        assert!(!s.in_tool_name());
        s.observe(&[CLOSE, OPEN]);
        assert!(s.in_tool_name(), "every parallel call is restricted");
        assert!(s.pick(&[0.0; 5]).is_err(), "an impossible name must not fall back to a free choice");
    }

    #[test]
    fn grammar_needs_every_name_to_be_spellable() {
        let markers = ToolCallMarkers { open: OPEN, close: None, think_open: None, think_close: None };
        let build = |h: &[&str]| {
            ToolNameGrammar::build(markers, &h.iter().map(|s| s.to_string()).collect::<Vec<_>>(), token_of)
        };
        assert!(build(&["\n<function=ok>"]).is_some());
        assert!(build(&["\n<function=ok>", "\n<function=é>"]).is_none());
        assert!(build(&[]).is_none());
    }

    #[test]
    fn draft_windows_keep_only_matching_tokens() {
        let row = |id: usize| {
            let mut v = vec![0.0f32; 8];
            v[id] = 1e4;
            HeadRow::Logits(v)
        };
        let mut s = selector(sampled(1.0));
        let logits = [row(3), row(5), row(6)];
        assert_eq!(s.pick_window(&logits, &[1, 3, 4]).unwrap(), [3, 5]);
        assert_eq!(s.pick_window(&logits, &[1, 3, 5]).unwrap(), [3, 5, 6]);
    }
}
