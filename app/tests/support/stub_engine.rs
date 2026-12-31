//! Stands in for `inferrax serve` in the tests. It binds, logs and answers `/health` like the
//! engine. A chat request is answered with the name of the model it asks for. `--stub-*` flags, passed through the free-form field, control its behaviour.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::exit;
use std::thread;
use std::time::Duration;

const HEALTH: &str = include_str!("../../fixtures/health.json");

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |flag: &str| {
        let at = args.iter().rposition(|a| a == flag)?;
        args.get(at + 1).cloned()
    };
    let parent = unsafe { libc::getppid() };
    thread::spawn(move || {
        // Do not outlive a test process that was killed.
        while unsafe { libc::getppid() } == parent {
            thread::sleep(Duration::from_millis(100));
        }
        exit(0);
    });
    if args.iter().any(|a| a == "--stub-ignore-term") {
        unsafe { libc::signal(libc::SIGTERM, libc::SIG_IGN) };
    }
    if let Some(path) = value("--stub-record") {
        let line = serde_json::json!({ "pid": std::process::id(), "args": args });
        let mut file = fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        file.write_all(format!("{line}\n").as_bytes()).unwrap();
    }
    eprintln!("\u{1b}[1mBooting\u{1b}[0m {}", value("--model").unwrap_or_default());
    if let Some(code) = value("--stub-exit") {
        eprintln!("inferrax: checkpoint is damaged");
        exit(code.parse().unwrap());
    }
    wait_for(value("--stub-bind-when"));

    let host = value("--host").unwrap();
    let host = if host.contains(':') { format!("[{host}]") } else { host };
    let addr = format!("{host}:{}", value("--port").unwrap());
    let listener = match TcpListener::bind(&addr) {
        Ok(listener) => listener,
        Err(e) => {
            eprintln!("inferrax: failed to bind {addr}: {e}");
            exit(1);
        }
    };
    println!("listening on {addr}");
    wait_for(value("--stub-serve-when"));

    let health = value("--stub-health");
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut request = Vec::new();
        let mut chunk = [0u8; 1024];
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            match stream.read(&mut chunk) {
                Ok(n) if n > 0 => request.extend_from_slice(&chunk[..n]),
                _ => break,
            }
        }
        let body = if request.starts_with(b"POST /v1/chat/completions ") {
            answer(&mut stream, request)
        } else {
            health.as_ref().map_or_else(|| HEALTH.to_owned(), |path| fs::read_to_string(path).unwrap())
        };
        let _ = write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    }
}

fn answer(stream: &mut impl Read, mut request: Vec<u8>) -> String {
    let end = request.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
    let length: usize = head.lines().find_map(|l| l.strip_prefix("content-length: ")).unwrap().parse().unwrap();
    let mut rest = vec![0; end + length - request.len()];
    stream.read_exact(&mut rest).unwrap();
    request.extend(rest);
    let body: serde_json::Value = serde_json::from_slice(&request[end..]).unwrap();
    assert_eq!(body["messages"][0]["role"], "user");
    let text = format!("Hello from {}.", body["model"].as_str().unwrap());
    serde_json::json!({ "choices": [{ "message": { "role": "assistant", "content": text } }] }).to_string()
}

fn wait_for(file: Option<String>) {
    if let Some(file) = file {
        while !Path::new(&file).exists() {
            thread::sleep(Duration::from_millis(10));
        }
    }
}
