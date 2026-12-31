//! Port checks and the health request.

use crate::args::{bare_host, health_host};
use crate::sockets::port_guard;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PortProbe {
    Free,
    Busy,
    /// The address cannot be used for another reason, for example an unknown host.
    Unusable(String),
}

/// Try the bind the engine will do. `TcpListener::bind` sets `SO_REUSEADDR` on macOS, and the
/// engine uses the same call, so recently closed connections do not make the port look busy.
pub fn probe(host: &str, port: u16) -> PortProbe {
    let bare = bare_host(host);
    let health = health_host(host);
    let mut hosts = vec![bare];
    if health != bare {
        // A wildcard bind succeeds even if another server holds the loopback address.
        hosts.push(&health);
    }
    let _guard = port_guard();
    for host in hosts {
        match TcpListener::bind((host, port)) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::AddrInUse => return PortProbe::Busy,
            Err(e) => return PortProbe::Unusable(e.to_string()),
        }
    }
    PortProbe::Free
}

/// A port that is free right now, close to `port` if possible.
pub fn suggest_port(host: &str, port: u16) -> Option<u16> {
    let free = |candidate: u16| {
        probe(host, candidate) == PortProbe::Free && probe("0.0.0.0", candidate) == PortProbe::Free
    };
    (port..=port.saturating_add(64))
        .skip(1)
        .find(|&candidate| free(candidate))
        .or_else(|| {
            let _guard = port_guard();
            let listener = TcpListener::bind((bare_host(host), 0)).ok()?;
            Some(listener.local_addr().ok()?.port())
        })
}

pub trait HealthTransport: Send + Sync {
    /// Fetch `/health` and return the body of a 200 reply.
    fn get_health(&self, addr: SocketAddr, timeout: Duration) -> io::Result<String>;
}

/// A small HTTP/1.1 client, enough for one local JSON request.
pub struct HttpTransport;

const MAX_REPLY: usize = 1 << 20;

impl HealthTransport for HttpTransport {
    fn get_health(&self, addr: SocketAddr, timeout: Duration) -> io::Result<String> {
        let request =
            format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nAccept: application/json\r\nConnection: close\r\n\r\n");
        exchange(addr, &request, timeout)
    }
}

/// Send JSON and return the body of a 200 reply.
pub fn post_json(addr: SocketAddr, path: &str, body: &str, timeout: Duration) -> io::Result<String> {
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: application/json\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    exchange(addr, &request, timeout)
}

fn exchange(addr: SocketAddr, request: &str, timeout: Duration) -> io::Result<String> {
    let deadline = Instant::now() + timeout;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(request.as_bytes())?;
    let mut reply = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        if let Some(body) = complete_body(&reply, false)? {
            return Ok(body);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(left))?;
        match stream.read(&mut chunk) {
            Ok(0) => {
                return complete_body(&reply, true)?.ok_or_else(|| io::ErrorKind::UnexpectedEof.into());
            }
            Ok(n) => reply.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
        if reply.len() > MAX_REPLY {
            return Err(invalid("the reply is too large"));
        }
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The body once it is complete, or `None` if more data is needed.
fn complete_body(reply: &[u8], closed: bool) -> io::Result<Option<String>> {
    let Some(end) = reply.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Ok(None);
    };
    let head = std::str::from_utf8(&reply[..end]).map_err(|_| invalid("the reply has bad headers"))?;
    let mut lines = head.lines();
    let status = lines.next().and_then(|line| line.split_whitespace().nth(1));
    if status != Some("200") {
        return Err(invalid("the engine refused the request"));
    }
    let length = lines
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok());
    let body = &reply[end + 4..];
    let body = match length {
        Some(length) if body.len() >= length => &body[..length],
        None if closed => body,
        _ => return Ok(None),
    };
    String::from_utf8(body.to_vec())
        .map(Some)
        .map_err(|_| invalid("the reply is not UTF-8"))
}
