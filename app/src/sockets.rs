//! Checks which process owns a listening TCP socket, using libproc and a trial bind.

use std::ffi::{c_int, c_void};
use std::io;
use std::mem::size_of;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Mutex, MutexGuard};

pub trait SocketOwnership: Send + Sync {
    /// Whether a connection to `addr` is answered by a socket that `pid` is listening on.
    fn owns_listener(&self, pid: u32, addr: SocketAddr) -> bool;
}

/// Hold this while a port is bound for a check, and while a process is started.
///
/// macOS cannot create a socket that is already marked close-on-exec, and a new process briefly
/// shares all descriptors of its parent. Without this lock, a process started during a check could
/// keep the checked port in use.
pub fn port_guard() -> MutexGuard<'static, ()> {
    static GUARD: Mutex<()> = Mutex::new(());
    GUARD.lock().unwrap_or_else(|e| e.into_inner())
}

const PROC_PIDLISTFDS: c_int = 1;
const PROC_PIDFDSOCKETINFO: c_int = 3;
const PROX_FDTYPE_SOCKET: u32 = 2;
const SOCKINFO_TCP: i32 = 2;
const TCPS_LISTEN: i32 = 1;
const INI_IPV4: u8 = 1;

unsafe extern "C" {
    fn proc_pidinfo(pid: c_int, flavor: c_int, arg: u64, buffer: *mut c_void, size: c_int) -> c_int;
    fn proc_pidfdinfo(pid: c_int, fd: c_int, flavor: c_int, buffer: *mut c_void, size: c_int) -> c_int;
}

/// `struct proc_fdinfo` from `<sys/proc_info.h>`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FdInfo {
    fd: i32,
    kind: u32,
}

/// `struct in_sockinfo`.
#[repr(C)]
#[derive(Clone, Copy)]
struct InetInfo {
    foreign_port: i32,
    local_port: i32,
    generation: u64,
    flags: u32,
    flow: u32,
    version: u8,
    ttl: u8,
    reserved: u32,
    foreign: [u8; 16],
    local: [u8; 16],
    v4_tos: u8,
    v6: [u32; 3],
}

/// `struct tcp_sockinfo`.
#[repr(C)]
#[derive(Clone, Copy)]
struct TcpInfo {
    inet: InetInfo,
    state: i32,
    timers: [i32; 4],
    segment: i32,
    flags: u32,
    reserved: u32,
    handle: u64,
}

/// `struct socket_fdinfo`, with the protocol union narrowed to its TCP member.
#[repr(C)]
#[derive(Clone, Copy)]
struct SocketInfo {
    file: [u64; 3],
    stat: [u64; 17],
    socket: u64,
    control_block: u64,
    socket_type: i32,
    protocol: i32,
    family: i32,
    options: [i16; 8],
    out_of_band: u32,
    receive: [u32; 6],
    send: [u32; 6],
    kind: i32,
    reserved: u32,
    tcp: TcpInfo,
    rest_of_union: [u8; 408],
}

const _: () = assert!(size_of::<InetInfo>() == 80);
const _: () = assert!(size_of::<TcpInfo>() == 120);
const _: () = assert!(size_of::<SocketInfo>() == 792);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Listener {
    addr: SocketAddr,
    accepts_v4: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Match {
    Exact,
    Wildcard,
}

impl Listener {
    fn matches(self, target: SocketAddr) -> Option<Match> {
        if self.addr.port() != target.port() {
            return None;
        }
        if self.addr.ip() == target.ip() {
            return Some(Match::Exact);
        }
        let same_family = self.addr.is_ipv6() == target.is_ipv6();
        let reaches = same_family || (target.is_ipv4() && self.accepts_v4);
        (self.addr.ip().is_unspecified() && reaches).then_some(Match::Wildcard)
    }
}

/// TCP sockets in the listen state owned by `pid`. Empty if the process cannot be read.
fn listeners(pid: c_int) -> Vec<Listener> {
    // SAFETY: a null buffer asks libproc for the size it needs.
    let needed = unsafe { proc_pidinfo(pid, PROC_PIDLISTFDS, 0, std::ptr::null_mut(), 0) };
    if needed <= 0 {
        return Vec::new();
    }
    let mut fds = vec![FdInfo::default(); needed as usize / size_of::<FdInfo>() + 32];
    let capacity = (fds.len() * size_of::<FdInfo>()) as c_int;
    // SAFETY: the buffer is writable for exactly `capacity` bytes.
    let used = unsafe { proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds.as_mut_ptr().cast(), capacity) };
    fds.truncate(used.max(0) as usize / size_of::<FdInfo>());
    fds.iter()
        .filter(|fd| fd.kind == PROX_FDTYPE_SOCKET)
        .filter_map(|fd| listener(pid, fd.fd))
        .collect()
}

fn socket_info(pid: c_int, fd: c_int) -> Option<SocketInfo> {
    let size = size_of::<SocketInfo>() as c_int;
    let mut info = std::mem::MaybeUninit::<SocketInfo>::zeroed();
    // SAFETY: the buffer is writable for `size` bytes, the size the kernel expects.
    let used = unsafe { proc_pidfdinfo(pid, fd, PROC_PIDFDSOCKETINFO, info.as_mut_ptr().cast(), size) };
    if used != size {
        return None;
    }
    // SAFETY: every field is a plain integer, so any bytes are valid.
    Some(unsafe { info.assume_init() })
}

fn listener(pid: c_int, fd: c_int) -> Option<Listener> {
    let info = socket_info(pid, fd)?;
    if info.kind != SOCKINFO_TCP || info.tcp.state != TCPS_LISTEN {
        return None;
    }
    let inet = info.tcp.inet;
    let ip = if info.family == libc::AF_INET6 {
        IpAddr::V6(Ipv6Addr::from(inet.local))
    } else {
        // An IPv4 address sits in the last four bytes of the shared field.
        let [.., a, b, c, d] = inet.local;
        IpAddr::V4(Ipv4Addr::new(a, b, c, d))
    };
    Some(Listener {
        addr: SocketAddr::new(ip, u16::from_be(inet.local_port as u16)),
        accepts_v4: inet.version & INI_IPV4 != 0,
    })
}

/// Bind `addr` with `SO_REUSEADDR` and release it at once.
///
/// Next to a wildcard listener this succeeds only if no other socket is bound to exactly `addr`.
/// Unlike a search through all processes, it also notices sockets of processes that libproc may
/// not read, such as those of other users.
///
/// The socket never listens, but it does hold the address until it is closed a moment later. A
/// connection that arrives in that instant may have to be retried, so this runs only for
/// wildcard listeners, where libproc alone cannot give the answer.
fn trial_bind(addr: SocketAddr) -> io::Result<()> {
    let _guard = port_guard();
    let check = |result: c_int| {
        if result < 0 { Err(io::Error::last_os_error()) } else { Ok(result) }
    };
    let family = if addr.is_ipv4() { libc::AF_INET } else { libc::AF_INET6 };
    // SAFETY: the new descriptor is checked and then owned only by `socket`.
    let socket = unsafe { OwnedFd::from_raw_fd(check(libc::socket(family, libc::SOCK_STREAM, 0))?) };
    let fd = socket.as_raw_fd();
    let on: c_int = 1;
    // SAFETY: `fd` is open, and `on` is readable for the length given.
    unsafe {
        check(libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC))?;
        check(libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            (&raw const on).cast(),
            size_of::<c_int>() as libc::socklen_t,
        ))?;
    }
    let bound = match addr {
        SocketAddr::V4(v4) => {
            let size = size_of::<libc::sockaddr_in>();
            let raw = libc::sockaddr_in {
                sin_len: size as u8,
                sin_family: family as libc::sa_family_t,
                sin_port: v4.port().to_be(),
                sin_addr: libc::in_addr { s_addr: u32::from_ne_bytes(v4.ip().octets()) },
                sin_zero: [0; 8],
            };
            // SAFETY: `raw` is a valid IPv4 socket address of `size` bytes.
            unsafe { libc::bind(fd, (&raw const raw).cast(), size as libc::socklen_t) }
        }
        SocketAddr::V6(v6) => {
            let size = size_of::<libc::sockaddr_in6>();
            let raw = libc::sockaddr_in6 {
                sin6_len: size as u8,
                sin6_family: family as libc::sa_family_t,
                sin6_port: v6.port().to_be(),
                sin6_flowinfo: v6.flowinfo(),
                sin6_addr: libc::in6_addr { s6_addr: v6.ip().octets() },
                sin6_scope_id: v6.scope_id(),
            };
            // SAFETY: `raw` is a valid IPv6 socket address of `size` bytes.
            unsafe { libc::bind(fd, (&raw const raw).cast(), size as libc::socklen_t) }
        }
    };
    check(bound).map(|_| ())
}

/// The real check, used by the app.
pub struct LibprocSockets;

impl SocketOwnership for LibprocSockets {
    fn owns_listener(&self, pid: u32, addr: SocketAddr) -> bool {
        let Ok(pid) = c_int::try_from(pid) else {
            return false;
        };
        let found: Vec<Match> = listeners(pid)
            .into_iter()
            .filter_map(|l| l.matches(addr))
            .collect();
        if found.contains(&Match::Exact) {
            return true;
        }
        // With a wildcard bind, another process can still hold the specific address, and the
        // kernel sends connections there instead. If that cannot be ruled out, the answer is no.
        !found.is_empty() && trial_bind(addr).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    /// Checks the hand-written struct layout against the kernel, without opening a port.
    #[test]
    fn reads_the_tcp_socket_of_another_process() {
        for family in [libc::AF_INET, libc::AF_INET6] {
            // SAFETY: the new descriptor is checked and then owned by `socket`.
            let socket = unsafe {
                let fd = libc::socket(family, libc::SOCK_STREAM, 0);
                assert!(fd >= 0, "{}", std::io::Error::last_os_error());
                OwnedFd::from_raw_fd(fd)
            };
            let mut child = Command::new("/bin/sleep")
                .arg("30")
                .stdin(Stdio::from(socket))
                .spawn()
                .unwrap();
            let pid = child.id() as c_int;
            let (info, found) = (socket_info(pid, 0), listeners(pid));
            child.kill().unwrap();
            child.wait().unwrap();

            let info = info.expect("libproc did not describe the socket");
            assert_eq!(info.family, family);
            assert_eq!(info.socket_type, libc::SOCK_STREAM);
            assert_eq!(info.protocol, libc::IPPROTO_TCP);
            assert_eq!(info.kind, SOCKINFO_TCP);
            assert_eq!(info.tcp.state, 0, "a new socket is closed");
            assert_eq!(info.tcp.inet.local_port, 0);
            assert_eq!(info.tcp.inet.version & INI_IPV4 != 0, family == libc::AF_INET);
            assert!(found.is_empty(), "a socket that does not listen is not a listener");
        }
    }

    #[test]
    fn matches_only_addresses_the_listener_answers() {
        let listener = |addr: &str, accepts_v4| Listener { addr: addr.parse().unwrap(), accepts_v4 };
        let v4: SocketAddr = "127.0.0.1:80".parse().unwrap();
        let v6: SocketAddr = "[::1]:80".parse().unwrap();
        assert!(listener("127.0.0.1:80", true).matches(v4) == Some(Match::Exact));
        assert!(listener("127.0.0.1:81", true).matches(v4).is_none());
        assert!(listener("127.0.0.2:80", true).matches(v4).is_none());
        assert!(listener("0.0.0.0:80", true).matches(v4) == Some(Match::Wildcard));
        assert!(listener("0.0.0.0:80", true).matches(v6).is_none());
        assert!(listener("[::]:80", false).matches(v6) == Some(Match::Wildcard));
        assert!(listener("[::]:80", true).matches(v4) == Some(Match::Wildcard));
        assert!(listener("[::]:80", false).matches(v4).is_none());
    }
}
