//! Decodes the engine's `/health` reply. Anything missing stays `None`.

use serde_json::Value;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Health {
    pub model: Option<String>,
    pub active_requests: Option<u64>,
    pub total_requests: Option<u64>,
    pub output_tokens_total: Option<u64>,
    pub prompt_tokens_total: Option<u64>,
    pub live_tok_s: Option<f64>,
    pub last_ttft_ms: Option<f64>,
    pub memory_bytes: Option<u64>,
    pub memory_peak_bytes: Option<u64>,
    /// Shares from 0 to 1. `None` until there is something to divide by.
    pub prefix_hit_rate: Option<f64>,
    pub expert_hit_rate: Option<f64>,
    pub draft_acceptance: Option<f64>,
}

impl Health {
    /// Accepts only a healthy reply from an Inferrax engine.
    pub fn decode(body: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(body).map_err(|e| format!("bad health reply: {e}"))?;
        if v["status"] != "ok" || v["engine"] != "inferrax" {
            return Err("the reply is not from a healthy Inferrax engine".into());
        }
        let int = |path: &str| v.pointer(path).and_then(Value::as_u64);
        let float = |path: &str| v.pointer(path).and_then(Value::as_f64);
        let hit_rate = |cache: &str| {
            let hits = int(&format!("/{cache}/hits"))?;
            share(hits, hits.checked_add(int(&format!("/{cache}/misses"))?)?)
        };
        Ok(Self {
            model: v["model"].as_str().map(str::to_owned),
            active_requests: int("/active_requests"),
            total_requests: int("/total_requests"),
            output_tokens_total: int("/throughput/output_tokens_total"),
            prompt_tokens_total: int("/throughput/prompt_tokens_total"),
            live_tok_s: float("/throughput/live_tok_s"),
            last_ttft_ms: float("/throughput/last_ttft_ms"),
            memory_bytes: int("/memory/phys_footprint_bytes"),
            memory_peak_bytes: int("/memory/phys_footprint_peak_bytes"),
            prefix_hit_rate: hit_rate("prefix_cache"),
            expert_hit_rate: hit_rate("expert_cache"),
            draft_acceptance: int("/speculative/accepted")
                .zip(int("/speculative/verified"))
                .and_then(|(accepted, verified)| share(accepted, verified)),
        })
    }
}

fn share(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
}
