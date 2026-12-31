//! `/health` keeps the contract that the macOS app reads its telemetry from.

use inferrax::{Server, ServerConfig};
use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write a one-layer checkpoint that always prefers the tokens "hello" and "world".
fn write_checkpoint(dir: &Path) {
    let config = json!({
        "model_type": "qwen3_next", "num_hidden_layers": 1, "hidden_size": 2,
        "linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 1,
        "linear_value_head_dim": 1, "linear_conv_kernel_dim": 2, "vocab_size": 5,
        "max_position_embeddings": 64, "layer_types": ["linear_attention"],
        "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    });
    let special = |id: u32, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    };
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [special(3, "<|im_start|>"), special(4, "<|im_end|>")],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {
            "type": "WordLevel",
            "vocab": {"hello": 0, "world": 1, "<unk>": 2, "<|im_start|>": 3, "<|im_end|>": 4},
            "unk_token": "<unk>"
        }
    });
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(dir.join("generation_config.json"), json!({"eos_token_id": [4]}).to_string()).unwrap();
    fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    let layer = |name: &str| format!("model.layers.0.{name}");
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".into(), vec![5, 2], vec![1., 0., 0., 1., 0.5, 0.5, 0.2, 0.8, 0., 0.]),
        ("lm_head.weight".into(), vec![5, 2], vec![2., 1., 1., 2., -2., -2., -2., -2., -2., -2.]),
        ("model.norm.weight".into(), vec![2], vec![1.; 2]),
        (layer("input_layernorm.weight"), vec![2], vec![1.; 2]),
        (layer("post_attention_layernorm.weight"), vec![2], vec![1.; 2]),
        (layer("linear_attn.in_proj_qkvz.weight"), vec![4, 2], vec![1., 0., 1., 0., 1., 0., 0., 1.]),
        (layer("linear_attn.in_proj_ba.weight"), vec![2, 2], vec![0.; 4]),
        (layer("linear_attn.conv1d.weight"), vec![3, 2, 1], vec![1.; 6]),
        (layer("linear_attn.A_log"), vec![1], vec![0.]),
        (layer("linear_attn.dt_bias"), vec![1], vec![0.]),
        (layer("linear_attn.norm.weight"), vec![1], vec![1.]),
        (layer("linear_attn.out_proj.weight"), vec![2, 1], vec![2., 0.]),
    ];
    for proj in ["gate", "up", "down"] {
        tensors.push((layer(&format!("mlp.{proj}_proj.weight")), vec![2, 2], vec![0.; 4]));
    }
    let (mut header, mut data) = (json!({}), Vec::new());
    for (name, shape, values) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header[name] = json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]});
    }
    let mut header = header.to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend(data);
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

fn call(addr: SocketAddr, method: &str, path: &str, body: &str) -> Value {
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{reply}");
    serde_json::from_str(body).unwrap()
}

fn assert_has_fields(expected: &Value, actual: &Value, path: &str) {
    for (key, value) in expected.as_object().into_iter().flatten() {
        let found = actual.get(key).unwrap_or_else(|| panic!("/health has no {path}/{key}"));
        assert_has_fields(value, found, &format!("{path}/{key}"));
    }
}

#[test]
fn health_reports_throughput_for_the_app() {
    let dir = TempDir(std::env::temp_dir().join(format!("inferrax-app-health-{}", std::process::id())));
    let _ = fs::remove_dir_all(&dir.0);
    fs::create_dir_all(&dir.0).unwrap();
    write_checkpoint(&dir.0);
    let mut config = ServerConfig::new(dir.0.clone());
    config.port = 0;
    config.model_name = "test-model".into();
    config.shared_cache_bytes = 0;
    config.expert_cache_bytes = 0;
    config.max_sequences = 2;
    config.max_model_len = Some(48);
    config.token_budget = 32;
    config.prefix_cache_disk_bytes = 0;
    // SAFETY: the checkpoint does not change until the server is gone.
    let server = unsafe { Server::start(config) }.unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let running = thread::spawn(move || server.run().unwrap());

    let health = || call(addr, "GET", "/health", "");
    let first = health();
    let fixture: Value = serde_json::from_str(include_str!("../app/fixtures/health.json")).unwrap();
    assert_has_fields(&fixture, &first, "");
    assert_eq!(
        first["throughput"],
        json!({"output_tokens_total": 0, "prompt_tokens_total": 0, "live_tok_s": 0.0, "last_ttft_ms": null})
    );

    // More requests than the 32 that the server keeps details of.
    let (mut prompt, mut output) = (0, 0);
    let mut last = (0, 0);
    let request = json!({"model": "test-model", "prompt": "hello world", "max_tokens": 2}).to_string();
    for i in 0..40 {
        let reply = call(addr, "POST", "/v1/completions", &request);
        prompt += reply["usage"]["prompt_tokens"].as_u64().unwrap();
        output += reply["usage"]["completion_tokens"].as_u64().unwrap();
        // The totals can change just after the reply arrives.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let now = health()["throughput"].clone();
            let totals = (
                now["prompt_tokens_total"].as_u64().unwrap(),
                now["output_tokens_total"].as_u64().unwrap(),
            );
            assert!(totals.0 >= last.0 && totals.1 >= last.1, "totals went down: {last:?} to {totals:?}");
            last = totals;
            if totals.0 >= prompt && totals.1 >= output && now["last_ttft_ms"].is_number() {
                break;
            }
            assert!(Instant::now() < deadline, "request {i}: {now}, expected {prompt} and {output}");
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(last.0, prompt, "prompt tokens are counted once per request");
    }
    assert!(prompt >= 40 && output >= 40);

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let idle = health();
        if idle["active_requests"] == 0 && idle["throughput"]["live_tok_s"] == 0.0 {
            assert!(idle["throughput"]["last_ttft_ms"].as_f64().unwrap() >= 0.0);
            break;
        }
        assert!(Instant::now() < deadline, "the server never became idle: {idle}");
        thread::sleep(Duration::from_millis(5));
    }
    shutdown.store(true, Ordering::Relaxed);
    running.join().unwrap();
}
