use inferrax::{Server, ServerConfig};
use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-server-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let f = Self(dir);
        fs::write(
            f.0.join("config.json"),
            json!({
                "model_type": "qwen3_next",
                "num_hidden_layers": 1,
                "hidden_size": 2,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 1,
                "linear_key_head_dim": 1,
                "linear_value_head_dim": 1,
                "linear_conv_kernel_dim": 2,
                "vocab_size": 5,
                "max_position_embeddings": 64,
                "layer_types": ["linear_attention"],
                "tie_word_embeddings": false,
                "rms_norm_eps": 1e-6
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            f.0.join("generation_config.json"),
            json!({"eos_token_id": [4]}).to_string(),
        )
        .unwrap();
        // Minimal valid HuggingFace tokenizers WordLevel JSON with ChatML control tokens.
        fs::write(
            f.0.join("tokenizer.json"),
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [
                    {"id": 3, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 4, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "hello": 0,
                        "world": 1,
                        "<unk>": 2,
                        "<|im_start|>": 3,
                        "<|im_end|>": 4
                    },
                    "unk_token": "<unk>"
                }
            })
            .to_string(),
        )
        .unwrap();

        let mut header = json!({});
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize], values: &[f32]| {
            let start = data.len();
            assert_eq!(shape.iter().product::<usize>(), values.len());
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            header[name] = json!({"dtype":"F32", "shape":shape, "data_offsets":[start, data.len()]});
        };
        add("model.embed_tokens.weight", &[5, 2], &[
            1.0, 0.0,
            0.0, 1.0,
            0.5, 0.5,
            0.2, 0.8,
            0.0, 0.0,
        ]);
        // Strongly prefer token 0 ("hello") and 1 ("world") so generation produces real text.
        add("lm_head.weight", &[5, 2], &[
            2.0, 1.0,
            1.0, 2.0,
            -2.0, -2.0,
            -2.0, -2.0,
            -2.0, -2.0,
        ]);
        add("model.norm.weight", &[2], &[1.0, 1.0]);
        let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
            add(&format!("model.layers.0.{name}"), shape, values);
        };
        layer("input_layernorm.weight", &[2], &[1.0, 1.0]);
        layer("post_attention_layernorm.weight", &[2], &[1.0, 1.0]);
        layer("linear_attn.in_proj_qkvz.weight", &[4, 2], &[1., 0., 1., 0., 1., 0., 0., 1.]);
        layer("linear_attn.in_proj_ba.weight", &[2, 2], &[0.; 4]);
        layer("linear_attn.conv1d.weight", &[3, 2, 1], &[1.; 6]);
        layer("linear_attn.A_log", &[1], &[0.]);
        layer("linear_attn.dt_bias", &[1], &[0.]);
        layer("linear_attn.norm.weight", &[1], &[1.]);
        layer("linear_attn.out_proj.weight", &[2, 1], &[2., 0.]);
        for proj in ["gate", "up", "down"] {
            layer(&format!("mlp.{proj}_proj.weight"), &[2, 2], &[0.; 4]);
        }

        let mut hdr = header.to_string();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(' ');
        }
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr.as_bytes());
        bytes.extend(data);
        fs::write(f.0.join("model.safetensors"), bytes).unwrap();
        f
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn http_call(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head.to_owned(), resp_body.to_owned())
}

#[test]
fn serves_openai_and_anthropic_sync_and_streaming_endpoints() {
    let f = Fixture::new();
    let mut cfg = ServerConfig::new(f.0.clone());
    cfg.port = 0;
    cfg.model_name = "test-model".to_owned();
    cfg.shared_cache_bytes = 0;
    cfg.expert_cache_bytes = 0;
    cfg.max_sequences = 3;
    cfg.max_model_len = Some(48);
    cfg.token_budget = 32;
    cfg.prefix_cache_disk_bytes = 0;

    // SAFETY: fixture directory stays immutable until after server thread joins.
    let server = unsafe { Server::start(cfg) }.unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || {
        server.run().unwrap();
    });

    // 1. Health & /v1/models & CORS OPTIONS
    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["engine"], "inferrax");
    assert_eq!(v["max_model_len"], 48);
    assert_eq!(v["concurrency"], 3);

    let (st, _, body) = http_call(addr, "GET", "/v1/models", None);
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "test-model");
    assert_eq!(v["data"][0]["max_model_len"], 48);
    assert_eq!(v["data"][0]["supports_dynamic_tools"], true);

    let (st, hdr, _) = http_call(addr, "OPTIONS", "/v1/messages", None);
    assert_eq!(st, 204);
    assert!(hdr.contains("Access-Control-Allow-Origin: *"));

    // 2. OpenAI /v1/chat/completions (non-streaming, Turn 1 -> Turn 2 prefix cache hit!)
    let req = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let turn1_reply = v["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
    assert!(!turn1_reply.is_empty());

    // Turn 2 extends Turn 1's conversation and must hit the warm GPU prefix cache.
    let req2 = json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": turn1_reply},
            {"role": "user", "content": "world"}
        ],
        "max_tokens": 2,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req2));
    assert_eq!(st, 200, "body={body}");
    let v2: Value = serde_json::from_str(&body).unwrap();
    assert!(
        v2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0,
        "expected OpenAI Turn 2 prefix cache hit, got: {v2}"
    );

    // 3. OpenAI /v1/chat/completions (SSE streaming + include_usage)
    let req = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st, hdr, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req));
    assert_eq!(st, 200);
    assert!(hdr.contains("text/event-stream"));
    assert!(body.contains("chat.completion.chunk"));
    assert!(body.contains("\"completion_tokens\":3"));
    assert!(body.contains("prompt_tokens_details"));
    assert!(body.contains("data: [DONE]"));

    // 4. OpenAI /v1/completions (non-streaming)
    let req = json!({
        "model": "test-model",
        "prompt": "hello",
        "max_tokens": 2
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/completions", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["usage"]["completion_tokens"], 2);

    // Sampling fields take effect: seeds repeat and vary, and invalid values are rejected.
    let sampled = |extra: Value| {
        let mut req = json!({"model": "test-model", "prompt": "hello", "max_tokens": 12});
        req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let (st, _, body) = http_call(addr, "POST", "/v1/completions", Some(&req.to_string()));
        let v: Value = serde_json::from_str(&body).unwrap();
        (st, v["choices"][0]["text"].as_str().unwrap_or_default().to_owned())
    };
    let hot = |seed: u64| sampled(json!({"temperature": 5, "seed": seed}));
    assert_eq!(hot(3), hot(3));
    assert!((0..8).map(hot).collect::<std::collections::BTreeSet<_>>().len() > 1);
    assert_eq!(sampled(json!({"temperature": 0})), sampled(json!({})));
    for bad in [json!({"temperature": -1}), json!({"top_p": 2}), json!({"top_k": "many"})] {
        assert_eq!(sampled(bad.clone()).0, 400, "{bad}");
    }

    // 5. Anthropic /v1/messages/count_tokens
    let req = json!({
        "model": "test-model",
        "system": "hello",
        "messages": [{"role": "user", "content": "world"}]
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/messages/count_tokens", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["input_tokens"].as_u64().unwrap() > 0);

    // Disabling parallel tools adds an instruction to the prompt even when counting only.
    let count_with_tools = |disable: bool| {
        let req = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": disable}
        })
        .to_string();
        let (st, _, body) = http_call(addr, "POST", "/v1/messages/count_tokens", Some(&req));
        assert_eq!(st, 200, "body={body}");
        serde_json::from_str::<Value>(&body).unwrap()["input_tokens"].as_u64().unwrap()
    };
    assert!(count_with_tools(true) > count_with_tools(false));

    // 6. Anthropic /v1/messages (non-streaming, with ?beta=true, cache_control, Turn 1 -> Turn 2 cache hit!)
    let req = json!({
        "model": "test-model",
        "max_tokens": 3,
        "system": [{"type": "text", "text": "world", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/messages?beta=true", Some(&req));
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert_eq!(v["content"][0]["type"], "text");
    assert_eq!(v["usage"]["output_tokens"], 3);
    assert!(v["usage"]["cache_creation_input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(v["usage"]["cache_read_input_tokens"], 0);
    assert_eq!(v["stop_reason"], "max_tokens");
    let anth_turn1 = v["content"][0]["text"].as_str().unwrap().to_owned();

    // Anthropic Turn 2 (SSE streaming) must hit the cached prefix and report cache_read_input_tokens > 0 in message_start.
    let req2 = json!({
        "model": "test-model",
        "max_tokens": 2,
        "stream": true,
        "system": [{"type": "text", "text": "world", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": anth_turn1},
            {"role": "user", "content": "world"}
        ]
    })
    .to_string();
    let (st, hdr, body) = http_call(addr, "POST", "/v1/messages", Some(&req2));
    assert_eq!(st, 200, "body={body}");
    assert!(hdr.contains("text/event-stream"));
    for ev in [
        "event: message_start",
        "event: ping",
        "event: content_block_start",
        "event: content_block_delta",
        "event: content_block_stop",
        "event: message_delta",
        "event: message_stop",
    ] {
        assert!(body.contains(ev), "missing SSE event '{ev}' in:\n{body}");
    }
    assert!(
        !body.contains("\"cache_read_input_tokens\":0"),
        "expected Anthropic Turn 2 SSE cache_read_input_tokens > 0 in:\n{body}"
    );

    // 7. Health endpoint reflects live prefix cache hits
    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    let h: Value = serde_json::from_str(&body).unwrap();
    assert!(h["prefix_cache"]["hits"].as_u64().unwrap() >= 2, "health={h}");
    assert!(h["prefix_cache"]["cached_tokens_read"].as_u64().unwrap() > 0, "health={h}");

    // 8. Error handling (400 invalid JSON + 404 unknown route)
    let (st, _, body) = http_call(addr, "POST", "/v1/messages", Some("{bad"));
    assert_eq!(st, 400);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "error");

    let (st, _, _) = http_call(addr, "GET", "/v1/nonexistent", None);
    assert_eq!(st, 404);

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

fn http_raw(addr: SocketAddr, raw_req: &[u8]) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(raw_req).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head.to_owned(), resp_body.to_owned())
}

#[test]
fn handles_context_truncation_chunked_transfer_validation_and_malformed_http() {
    let f = Fixture::new();
    let mut cfg = ServerConfig::new(f.0.clone());
    cfg.port = 0;
    cfg.model_name = "test-model".to_owned();
    cfg.shared_cache_bytes = 0;
    cfg.expert_cache_bytes = 0;
    cfg.max_sequences = 2;
    cfg.max_model_len = Some(14);
    cfg.token_budget = 32;
    cfg.prefix_cache_disk_bytes = 0;

    // SAFETY: fixture directory stays immutable until after server thread joins.
    let server = unsafe { Server::start(cfg) }.unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || {
        server.run().unwrap();
    });

    // 1. Context-limit truncation (`max_model_len=14`, `max_tokens=100`):
    //    must report `"length"` / `"max_tokens"` / `"incomplete"` (and SSE `response.incomplete`).
    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/completions",
        Some(&json!({"model": "test-model", "prompt": "hello world hello world hello world", "max_tokens": 100}).to_string()),
    );
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length", "v={v}");

    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/completions",
        Some(&json!({"model": "test-model", "prompt": "hello world hello world", "max_tokens": 100, "stream": true, "stream_options": {"include_usage": true}}).to_string()),
    );
    assert_eq!(st, 200, "body={body}");
    assert!(body.contains("\"finish_reason\":\"length\""), "body={body}");
    assert!(body.contains("prompt_tokens_details"), "body={body}");

    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({"model": "test-model", "messages": [{"role": "user", "content": "hello world"}], "max_tokens": 100}).to_string()),
    );
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length", "v={v}");

    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/responses",
        Some(&json!({"model": "test-model", "input": "hello world", "max_output_tokens": 100}).to_string()),
    );
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "incomplete", "v={v}");
    assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens", "v={v}");

    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/responses",
        Some(&json!({"model": "test-model", "input": "hello world", "max_output_tokens": 100, "stream": true}).to_string()),
    );
    assert_eq!(st, 200, "body={body}");
    assert!(body.contains("event: response.incomplete"), "expected response.incomplete SSE event:\n{body}");
    assert!(!body.contains("event: response.completed"), "unexpected response.completed on incomplete:\n{body}");

    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/messages",
        Some(&json!({"model": "test-model", "messages": [{"role": "user", "content": "hello world"}], "max_tokens": 100}).to_string()),
    );
    assert_eq!(st, 200, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stop_reason"], "max_tokens", "v={v}");

    // 2. Prompt exceeding max_model_len=14 reports `max_model_len=14`, NOT `15`.
    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/completions",
        Some(&json!({"model": "test-model", "prompt": "hello ".repeat(15), "max_tokens": 4}).to_string()),
    );
    assert_eq!(st, 400, "body={body}");
    assert!(body.contains("max_model_len=14"), "body={body}");

    // 3. Explicit invalid max_tokens (0 / negative) rejected with 400.
    let (st, _, _) = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({"model": "test-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 0}).to_string()),
    );
    assert_eq!(st, 400);
    let (st, _, body) = http_call(
        addr,
        "POST",
        "/v1/messages",
        Some(&json!({"model": "test-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": -3}).to_string()),
    );
    assert_eq!(st, 400);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["type"], "error");

    // 4. Chunked transfer encoding with multiple chunks + trailing headers works.
    let payload = json!({"model": "test-model", "prompt": "hello", "max_tokens": 2}).to_string();
    let mid = payload.len() / 2;
    let chunked_req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x};ext=1\r\n{}\r\n{:x}\r\n{}\r\n0\r\nX-Trailer: ok\r\n\r\n",
        mid,
        &payload[..mid],
        payload.len() - mid,
        &payload[mid..]
    );
    let (st, _, body) = http_raw(addr, chunked_req.as_bytes());
    assert_eq!(st, 200, "chunked body={body}");

    // 5. Malformed HTTP framing: bad chunk terminator, conflicting Content-Length, `+` Content-Length,
    //    oversized Expect: 100-continue (must NOT send 100 Continue!), oversized header line.
    let (st, _, _) = http_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n",
    );
    assert_eq!(st, 400);

    let (st, _, _) = http_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}",
    );
    assert_eq!(st, 400);

    let (st, _, _) = http_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +2\r\n\r\n{}",
    );
    assert_eq!(st, 400);

    let (st, head, _) = http_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 999999999\r\n\r\n",
    );
    assert_eq!(st, 413);
    assert!(!head.contains("100 Continue"), "must reject oversized body before 100 Continue: {head}");

    let mut huge_hdr = b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: ".to_vec();
    huge_hdr.extend(std::iter::repeat_n(b'A', 70 * 1024));
    huge_hdr.extend_from_slice(b"\r\n\r\n");
    let (st, _, _) = http_raw(addr, &huge_hdr);
    assert_eq!(st, 413);

    // 6. `/v1/models/:id` and `/v1/harness` work cleanly.
    let (st, _, body) = http_call(addr, "GET", "/v1/models/org%2Fcustom-model", None);
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["id"], "org/custom-model");

    let (st, _, body) = http_call(addr, "GET", "/v1/harness", None);
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["harness"], "openai");

    // 7. Abrupt client disconnect mid-stream cleans up cleanly and server keeps serving.
    {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = json!({"model": "test-model", "prompt": "hello", "max_tokens": 8, "stream": true}).to_string();
        let raw = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{req}",
            req.len()
        );
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut tiny = [0u8; 16];
        let _ = s.read(&mut tiny);
        // Drop socket immediately mid-stream.
    }
    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200, "server must stay healthy after abrupt disconnect: {body}");

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

#[test]
fn server_ssd_prefix_cache_persists_across_restart_and_clear_endpoint_works() {
    let f = Fixture::new();
    let cache_dir = std::env::temp_dir().join(format!(
        "emlx-server-ssd-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&cache_dir);

    let make_cfg = |disk_bytes: u64| {
        let mut cfg = ServerConfig::new(f.0.clone());
        cfg.port = 0;
        cfg.model_name = "test-model".to_owned();
        cfg.shared_cache_bytes = 0;
        cfg.expert_cache_bytes = 0;
        cfg.max_sequences = 2;
        cfg.max_model_len = Some(48);
        cfg.token_budget = 32;
        cfg.prefix_cache_entries = 0; // pure zero-RAM SSD tier!
        cfg.prefix_cache_dir = Some(cache_dir.clone());
        cfg.prefix_cache_disk_bytes = disk_bytes;
        cfg.prefix_cache_min_tokens = 1;
        cfg
    };

    // 1. Server #1: handles Turn 1, writes snapshots to SSD, shuts down cleanly (drains writer).
    let turn1_reply = {
        let server = unsafe { Server::start(make_cfg(64 << 20)) }.unwrap();
        let addr = server.local_addr();
        let shutdown = server.shutdown_handle();
        let handle = thread::spawn(move || server.run().unwrap());

        let req1 = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 3,
            "stream": false
        })
        .to_string();
        let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req1));
        assert_eq!(st, 200, "body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        let reply = v["choices"][0]["message"]["content"].as_str().unwrap().to_owned();

        shutdown.store(true, Ordering::Relaxed);
        handle.join().unwrap();
        reply
    };

    // Build Turn 2 extending Turn 1.
    let req2 = json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hello world"},
            {"role": "assistant", "content": turn1_reply},
            {"role": "user", "content": "hello"}
        ],
        "max_tokens": 4,
        "stream": false
    })
    .to_string();

    // Cold reference server (no disk cache, no RAM cache) for exact greedy parity.
    let expected_turn2 = {
        let server = unsafe { Server::start(make_cfg(0)) }.unwrap();
        let addr = server.local_addr();
        let shutdown = server.shutdown_handle();
        let handle = thread::spawn(move || server.run().unwrap());
        let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req2));
        assert_eq!(st, 200, "body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let reply = v["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
        shutdown.store(true, Ordering::Relaxed);
        handle.join().unwrap();
        reply
    };

    // 2. Server #2 (fresh restart on the same SSD dir, 0 RAM entries): must hit SSD and match cold bit-exact!
    {
        let server = unsafe { Server::start(make_cfg(64 << 20)) }.unwrap();
        let addr = server.local_addr();
        let shutdown = server.shutdown_handle();
        let handle = thread::spawn(move || server.run().unwrap());

        let (st, _, body) = http_call(addr, "GET", "/health", None);
        assert_eq!(st, 200);
        let h: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(h["prefix_cache"]["disk_enabled"], true, "health={h}");
        assert_eq!(h["prefix_cache"]["ram_entries"], 0, "health={h}");
        assert!(h["prefix_cache"]["disk_entries"].as_u64().unwrap() >= 1, "health={h}");
        assert!(h["prefix_cache"]["disk_bytes"].as_u64().unwrap() > 0, "health={h}");
        assert_eq!(h["prefix_cache"]["disk_cap_bytes"], 64u64 << 20);
        assert_eq!(h["prefix_cache"]["disk_bytes_read"], 0, "startup must not read payloads: {h}");

        let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req2));
        assert_eq!(st, 200, "body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(
            v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0,
            "expected SSD prefix cache hit after restart: {v}"
        );
        let actual_turn2 = v["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
        assert_eq!(actual_turn2, expected_turn2, "cross-restart SSD reply must match cold prefill bit-for-bit");

        let (st, _, body) = http_call(addr, "GET", "/health", None);
        assert_eq!(st, 200);
        let h: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(h["prefix_cache"]["disk_hits"], 1, "health={h}");
        assert!(h["prefix_cache"]["disk_tokens_restored"].as_u64().unwrap() > 0, "health={h}");
        assert!(h["prefix_cache"]["disk_bytes_read"].as_u64().unwrap() > 0, "health={h}");

        // 3. POST /v1/cache/clear clears SSD files and updates /health.
        let (st, _, body) = http_call(addr, "POST", "/v1/cache/clear", None);
        assert_eq!(st, 200, "body={body}");
        let cl: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(cl["cleared"], true, "clear={cl}");
        assert!(cl["disk_files_cleared"].as_u64().unwrap() >= 1, "clear={cl}");

        let (st, _, body) = http_call(addr, "GET", "/health", None);
        assert_eq!(st, 200);
        let h: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(h["prefix_cache"]["disk_entries"], 0, "health={h}");

        shutdown.store(true, Ordering::Relaxed);
        handle.join().unwrap();
    }

    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn server_cache_clear_enforces_loopback_only_ipv4_ipv6_and_blocks_wildcard_bind() {
    let f = Fixture::new();
    let make_cfg = |host: &str| {
        let mut cfg = ServerConfig::new(f.0.clone());
        cfg.host = host.to_owned();
        cfg.port = 0;
        cfg.model_name = "test-model".to_owned();
        cfg.shared_cache_bytes = 0;
        cfg.expert_cache_bytes = 0;
        cfg.max_sequences = 2;
        cfg.max_model_len = Some(32);
        cfg.token_budget = 16;
        cfg.prefix_cache_disk_bytes = 0;
        cfg
    };

    // 1. IPv4 loopback `127.0.0.1` -> 200 OK.
    {
        let server = unsafe { Server::start(make_cfg("127.0.0.1")) }.unwrap();
        let addr = server.local_addr();
        let shutdown = server.shutdown_handle();
        let h = thread::spawn(move || server.run().unwrap());
        let (st, _, body) = http_call(addr, "POST", "/v1/cache/clear", None);
        assert_eq!(st, 200, "127.0.0.1 cache clear failed: {body}");
        shutdown.store(true, Ordering::Relaxed);
        h.join().unwrap();
    }

    // 2. IPv6 loopback `::1` -> 200 OK.
    if let Ok(server) = unsafe { Server::start(make_cfg("::1")) } {
        let addr = server.local_addr();
        let shutdown = server.shutdown_handle();
        let h = thread::spawn(move || server.run().unwrap());
        let (st, _, body) = http_call(addr, "POST", "/v1/cache/clear", None);
        assert_eq!(st, 200, "::1 cache clear failed: {body}");
        shutdown.store(true, Ordering::Relaxed);
        h.join().unwrap();
    }

    // 3. Wildcard bind `0.0.0.0` -> MUST refuse `POST /v1/cache/clear` with 403 Forbidden even from 127.0.0.1!
    {
        let server = unsafe { Server::start(make_cfg("0.0.0.0")) }.unwrap();
        let port = server.local_addr().port();
        let connect_addr = SocketAddr::from(([127, 0, 0, 1], port));
        let shutdown = server.shutdown_handle();
        let h = thread::spawn(move || server.run().unwrap());
        let (st, _, body) = http_call(connect_addr, "POST", "/v1/cache/clear", None);
        assert_eq!(st, 403, "0.0.0.0 must NEVER expose POST /v1/cache/clear: {body}");
        shutdown.store(true, Ordering::Relaxed);
        h.join().unwrap();
    }
}

#[test]
fn server_health_and_telemetry_show_live_ssd_writes_and_completed_disk_tokens() {
    let f = Fixture::new();
    let cache_dir = std::env::temp_dir().join(format!(
        "emlx-server-live-ssd-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&cache_dir);

    let mut cfg = ServerConfig::new(f.0.clone());
    cfg.port = 0;
    cfg.model_name = "test-model".to_owned();
    cfg.shared_cache_bytes = 0;
    cfg.expert_cache_bytes = 0;
    cfg.max_sequences = 2;
    cfg.max_model_len = Some(48);
    cfg.token_budget = 32;
    cfg.prefix_cache_entries = 0;
    cfg.prefix_cache_dir = Some(cache_dir.clone());
    cfg.prefix_cache_disk_bytes = 64 << 20;
    cfg.prefix_cache_min_tokens = 1;

    let server = unsafe { Server::start(cfg) }.unwrap();
    let addr = server.local_addr();
    let telemetry = server.telemetry();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || server.run().unwrap());

    // Turn 1: queues async SSD snapshot; engine then goes idle.
    let req1 = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 3,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req1));
    assert_eq!(st, 200, "body={body}");
    let reply1 = serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();

    // Poll `/health` while server is IDLE (no second request!): live KvStore stats must update
    // once the background writer finishes instead of remaining stuck at 0 entries / 1 pending!
    let mut saw_live = false;
    for _ in 0..40 {
        let (st, _, body) = http_call(addr, "GET", "/health", None);
        assert_eq!(st, 200);
        let h: Value = serde_json::from_str(&body).unwrap();
        if h["prefix_cache"]["disk_entries"].as_u64().unwrap_or(0) >= 1
            && h["prefix_cache"]["disk_writes"].as_u64().unwrap_or(0) >= 1
            && h["prefix_cache"]["disk_pending_writes"].as_u64().unwrap_or(1) == 0
        {
            saw_live = true;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(25));
    }
    assert!(saw_live, "idle /health must reflect completed background SSD writes live");
    let dash1 = telemetry.dashboard_sample();
    assert!(dash1.disk_entries >= 1 && dash1.disk_bytes > 0);

    // Turn 2 hits SSD: CompletedReqView in telemetry MUST record `disk_tokens > 0`!
    let req2 = json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hello world"},
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": "hello"}
        ],
        "max_tokens": 3,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req2));
    assert_eq!(st, 200, "body={body}");
    let dash2 = telemetry.dashboard_sample();
    let last = dash2.recent.last().expect("completed request recorded in telemetry");
    assert!(
        last.disk_tokens > 0 && last.disk_tokens == last.cached_tokens,
        "completed request telemetry lost disk_tokens: {last:?}"
    );

    // Clear cache -> immediate `/health` must synchronously observe 0 entries.
    let (st, _, _) = http_call(addr, "POST", "/v1/cache/clear", None);
    assert_eq!(st, 200);
    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    let h: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(h["prefix_cache"]["ram_entries"], 0);
    assert_eq!(h["prefix_cache"]["disk_entries"], 0);

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&cache_dir);
}
