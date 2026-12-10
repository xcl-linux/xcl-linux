//! Winsock on Linux sockets, for a console without a network cable.
//!
//! Ported from VIctoria's `modules/net.rs` policy:
//! * connects and datagram sends to anything but 127.0.0.0/8 and ::1 fail
//!   with `WSAENETUNREACH`;
//! * forward lookups other than `localhost`, the machine's own name and IP
//!   literals fail with `WSAHOST_NOT_FOUND`; reverse lookups come back
//!   numeric (`localhost` for loopback), or fail if a name is required;
//! * a bind to all interfaces is narrowed to loopback, any other non-loopback
//!   address is `WSAEADDRNOTAVAIL`.
//!
//! A `SOCKET` is the Linux file descriptor. Structures are Windows' layouts:
//! `AF_INET6` is 23, `ADDRINFOA` orders its fields differently, `fd_set` is
//! a count and 64 sockets, `hostent` has 16-bit type and length.

use std::cell::RefCell;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use crate::{ansi_opt, last_error, once, set_last_error};

pub type Socket = u64;
pub const INVALID_SOCKET: Socket = !0;
pub const SOCKET_ERROR: i32 = -1;

pub const AF_INET: u16 = 2;
pub const AF_INET6: u16 = 23;

pub const WSAEINTR: i32 = 10004;
pub const WSAEBADF: i32 = 10009;
pub const WSAEACCES: i32 = 10013;
pub const WSAEFAULT: i32 = 10014;
pub const WSAEINVAL: i32 = 10022;
pub const WSAEMFILE: i32 = 10024;
pub const WSAEWOULDBLOCK: i32 = 10035;
pub const WSAENOTSOCK: i32 = 10038;
pub const WSAENOPROTOOPT: i32 = 10042;
pub const WSAESOCKTNOSUPPORT: i32 = 10044;
pub const WSAEAFNOSUPPORT: i32 = 10047;
pub const WSAEADDRNOTAVAIL: i32 = 10049;
pub const WSAENETUNREACH: i32 = 10051;
pub const WSATYPE_NOT_FOUND: i32 = 10109;
pub const WSAHOST_NOT_FOUND: i32 = 11001;
pub const WSATRY_AGAIN: i32 = 11002;
pub const WSANO_RECOVERY: i32 = 11003;

const FIONBIO: i32 = 0x8004_667e_u32 as i32;
const FIONREAD: i32 = 0x4004_667f;
const SIOCATMARK: i32 = 0x4004_7307;

/// Winsock's code for a Linux `errno`; most are 10000 + the BSD number.
pub fn wsa_from_errno(e: i32) -> i32 {
    use libc::*;
    match e {
        EINTR => WSAEINTR,
        EBADF => WSAEBADF,
        EACCES | EPERM => WSAEACCES,
        EFAULT => WSAEFAULT,
        EINVAL => WSAEINVAL,
        EMFILE | ENFILE => WSAEMFILE,
        EAGAIN | EINPROGRESS => WSAEWOULDBLOCK,
        EALREADY => 10037,
        ENOTSOCK => WSAENOTSOCK,
        EDESTADDRREQ => 10039,
        EMSGSIZE => 10040,
        EPROTOTYPE => 10041,
        ENOPROTOOPT => WSAENOPROTOOPT,
        EPROTONOSUPPORT => 10043,
        ESOCKTNOSUPPORT => WSAESOCKTNOSUPPORT,
        EOPNOTSUPP => 10045,
        EPFNOSUPPORT => 10046,
        EAFNOSUPPORT => WSAEAFNOSUPPORT,
        EADDRINUSE => 10048,
        EADDRNOTAVAIL => WSAEADDRNOTAVAIL,
        ENETDOWN => 10050,
        ENETUNREACH => WSAENETUNREACH,
        ENETRESET => 10052,
        ECONNABORTED => 10053,
        ECONNRESET | EPIPE => 10054,
        ENOBUFS | ENOMEM => 10055,
        EISCONN => 10056,
        ENOTCONN => 10057,
        ESHUTDOWN => 10058,
        ETIMEDOUT => 10060,
        ECONNREFUSED => 10061,
        EHOSTDOWN => 10064,
        EHOSTUNREACH => 10065,
        _ => WSAEINVAL,
    }
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn fail(code: i32) -> i32 {
    set_last_error(code as u32);
    SOCKET_ERROR
}

/// A failed libc call: the error from `errno`.
fn fail_errno() -> i32 {
    fail(wsa_from_errno(errno()))
}

/// The libc result `r`: as is, or `SOCKET_ERROR` with the error set.
fn check(r: isize) -> i32 {
    if r < 0 { fail_errno() } else { r as i32 }
}

fn fd(s: Socket) -> i32 {
    if s > i32::MAX as u64 { -1 } else { s as i32 }
}

// --- Addresses ---------------------------------------------------------------------

/// A Windows `sockaddr` of `len` bytes (IPv4 or IPv6).
pub fn socket_addr(addr: *const u8, len: i32) -> Option<SocketAddr> {
    let len = usize::try_from(len).ok()?;
    if addr.is_null() || len < 4 {
        return None;
    }
    // SAFETY: the title passes `len` readable bytes.
    let b = unsafe { std::slice::from_raw_parts(addr, len) };
    let port = u16::from_be_bytes([b[2], b[3]]);
    match u16::from_le_bytes([b[0], b[1]]) {
        AF_INET if len >= 16 => Some((<[u8; 4]>::try_from(&b[4..8]).ok()?, port).into()),
        AF_INET6 if len >= 28 => {
            let ip = Ipv6Addr::from(<[u8; 16]>::try_from(&b[8..24]).ok()?);
            let flow = u32::from_be_bytes(b[4..8].try_into().ok()?);
            let scope = u32::from_le_bytes(b[24..28].try_into().ok()?);
            Some(SocketAddr::V6(std::net::SocketAddrV6::new(ip, port, flow, scope)))
        }
        _ => None,
    }
}

/// The Linux `sockaddr` of a Windows one: the same bytes, the family renumbered.
fn to_linux(addr: *const u8, len: i32) -> Option<(libc::sockaddr_storage, libc::socklen_t)> {
    let len = usize::try_from(len).ok()?;
    if addr.is_null() || len < 2 || len > std::mem::size_of::<libc::sockaddr_storage>() {
        return None;
    }
    // SAFETY: zeroed POD.
    let mut ss: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    // SAFETY: `len` readable bytes in, fits in `ss` (checked).
    unsafe { std::ptr::copy_nonoverlapping(addr, &raw mut ss as *mut u8, len) };
    ss.ss_family = match ss.ss_family {
        AF_INET6 => libc::AF_INET6 as u16,
        1 => libc::AF_UNIX as u16,
        f => f,
    };
    Some((ss, len as libc::socklen_t))
}

/// Writes a Linux `sockaddr` into a Windows one of `*len` bytes (truncating
/// like Winsock: `WSAEFAULT` if it does not fit), updating `*len`.
fn from_linux(ss: &libc::sockaddr_storage, sslen: libc::socklen_t, out: *mut u8, len: *mut i32) -> bool {
    if out.is_null() || len.is_null() {
        return true;
    }
    let mut b = [0u8; std::mem::size_of::<libc::sockaddr_storage>()];
    let n = (sslen as usize).min(b.len());
    // SAFETY: `ss` is `sslen` (clamped) bytes.
    unsafe { std::ptr::copy_nonoverlapping(ss as *const _ as *const u8, b.as_mut_ptr(), n) };
    let fam = match ss.ss_family as i32 {
        libc::AF_INET6 => AF_INET6,
        libc::AF_UNIX => 1,
        f => f as u16,
    };
    b[..2].copy_from_slice(&fam.to_le_bytes());
    // SAFETY: the caller's length.
    let cap = unsafe { *len };
    if cap < n as i32 {
        fail(WSAEFAULT);
        return false;
    }
    // SAFETY: the caller's buffer of `cap` >= `n` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), out, n);
        *len = n as i32;
    }
    true
}

fn loopback(ip: IpAddr) -> bool {
    ip.to_canonical().is_loopback()
}

/// `localhost` or a loopback literal (bracketed IPv6 too).
pub fn loopback_name(name: &str) -> bool {
    let bare = name.trim_start_matches('[').trim_end_matches(']');
    bare.eq_ignore_ascii_case("localhost") || bare.parse().is_ok_and(loopback)
}

fn shown(a: Option<SocketAddr>) -> String {
    a.map_or_else(|| "not an IP address".into(), |a| a.to_string())
}

/// True for a loopback `sockaddr`; otherwise logs it and sets `WSAENETUNREACH`.
fn reachable(what: &'static str, addr: *const u8, len: i32) -> bool {
    match socket_addr(addr, len) {
        Some(a) if loopback(a.ip()) => true,
        a => {
            once(what, shown(a));
            set_last_error(WSAENETUNREACH as u32);
            false
        }
    }
}

fn host_name() -> String {
    let mut b = [0u8; 256];
    // SAFETY: our buffer.
    unsafe { libc::gethostname(b.as_mut_ptr() as *mut _, b.len() - 1) };
    let n = b.iter().position(|&c| c == 0).unwrap_or(0);
    String::from_utf8_lossy(&b[..n]).into_owned()
}

/// What a forward lookup of `name` may answer without a network: `Some`
/// loopback (for `localhost` and our own name) or the literal, else `None`
/// (and `WSAHOST_NOT_FOUND`).
fn resolve_local(name: &str) -> Option<Option<IpAddr>> {
    if name.is_empty() || name.eq_ignore_ascii_case("localhost") || name.eq_ignore_ascii_case(&host_name()) {
        return Some(None);
    }
    if let Ok(ip) = name.trim_start_matches('[').trim_end_matches(']').parse::<IpAddr>() {
        return Some(Some(ip));
    }
    once("network name lookup blocked", name.to_string());
    set_last_error(WSAHOST_NOT_FOUND as u32);
    None
}

// --- Start-up and errors -----------------------------------------------------------

/// `WSADATA` (x64): versions, two shorts, a vendor pointer, then the
/// description (257) and status (129) strings.
pub unsafe extern "win64" fn WSAStartup(version: u16, data: *mut u8) -> i32 {
    if data.is_null() {
        return WSAEFAULT;
    }
    let v = if version == 0 || (version & 0xff) > 2 { 0x0202 } else { version };
    // SAFETY: the caller's WSADATA (408 bytes on x64).
    unsafe {
        std::ptr::write_bytes(data, 0, 408);
        (data as *mut u16).write_unaligned(v);
        (data.add(2) as *mut u16).write_unaligned(0x0202);
        let d = b"WinSock 2.0";
        std::ptr::copy_nonoverlapping(d.as_ptr(), data.add(16), d.len());
        let s = b"Running";
        std::ptr::copy_nonoverlapping(s.as_ptr(), data.add(16 + 257), s.len());
    }
    0
}

pub extern "win64" fn WSACleanup() -> i32 {
    0
}

pub extern "win64" fn WSAGetLastError() -> i32 {
    last_error() as i32
}

pub extern "win64" fn WSASetLastError(e: i32) {
    set_last_error(e as u32);
}

pub extern "win64" fn htons(v: u16) -> u16 {
    v.to_be()
}
pub extern "win64" fn ntohs(v: u16) -> u16 {
    u16::from_be(v)
}
pub extern "win64" fn htonl(v: u32) -> u32 {
    v.to_be()
}
pub extern "win64" fn ntohl(v: u32) -> u32 {
    u32::from_be(v)
}

// --- Sockets ------------------------------------------------------------------------

pub extern "win64" fn socket(af: i32, kind: i32, proto: i32) -> Socket {
    let af = match af as u16 {
        AF_INET6 => libc::AF_INET6,
        0 => libc::AF_INET,
        a => a as i32,
    };
    // SAFETY: plain syscall.
    let s = unsafe { libc::socket(af, kind | libc::SOCK_CLOEXEC, proto) };
    if s < 0 {
        fail_errno();
        return INVALID_SOCKET;
    }
    s as Socket
}

pub extern "win64" fn closesocket(s: Socket) -> i32 {
    // SAFETY: plain syscall on the title's socket.
    check(unsafe { libc::close(fd(s)) } as isize).min(0)
}

pub extern "win64" fn bind(s: Socket, name: *const u8, len: i32) -> i32 {
    let Some((mut ss, sl)) = to_linux(name, len) else { return fail(WSAEFAULT) };
    match socket_addr(name, len) {
        Some(a) if loopback(a.ip()) => {}
        Some(a) if a.ip().is_unspecified() => {
            once("network bind narrowed to loopback", a.to_string());
            let p = &raw mut ss as *mut u8;
            // SAFETY: inside `ss`: the IPv4 address or the last byte of the IPv6 one.
            unsafe {
                match a {
                    SocketAddr::V4(_) => std::ptr::copy_nonoverlapping([127u8, 0, 0, 1].as_ptr(), p.add(4), 4),
                    SocketAddr::V6(_) => *p.add(23) = 1,
                }
            }
        }
        a => {
            once("network bind blocked", shown(a));
            return fail(WSAEADDRNOTAVAIL);
        }
    }
    // SAFETY: a sockaddr of `sl` bytes.
    check(unsafe { libc::bind(fd(s), &raw const ss as *const _, sl) } as isize)
}

pub extern "win64" fn listen(s: Socket, backlog: i32) -> i32 {
    // SAFETY: plain syscall.
    check(unsafe { libc::listen(fd(s), backlog.clamp(0, 4096)) } as isize)
}

pub extern "win64" fn accept(s: Socket, addr: *mut u8, len: *mut i32) -> Socket {
    // SAFETY: zeroed POD.
    let mut ss: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    let mut sl = std::mem::size_of_val(&ss) as libc::socklen_t;
    // SAFETY: our storage.
    let c = unsafe { libc::accept4(fd(s), &raw mut ss as *mut _, &mut sl, libc::SOCK_CLOEXEC) };
    if c < 0 {
        fail_errno();
        return INVALID_SOCKET;
    }
    if !from_linux(&ss, sl, addr, len) {
        // SAFETY: the socket we just made.
        unsafe { libc::close(c) };
        return INVALID_SOCKET;
    }
    c as Socket
}

pub extern "win64" fn connect(s: Socket, name: *const u8, len: i32) -> i32 {
    if !reachable("network connect blocked", name, len) {
        return SOCKET_ERROR;
    }
    let Some((ss, sl)) = to_linux(name, len) else { return fail(WSAEFAULT) };
    // SAFETY: a sockaddr of `sl` bytes.
    check(unsafe { libc::connect(fd(s), &raw const ss as *const _, sl) } as isize)
}

fn sock_name(s: Socket, addr: *mut u8, len: *mut i32, peer: bool) -> i32 {
    // SAFETY: zeroed POD.
    let mut ss: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    let mut sl = std::mem::size_of_val(&ss) as libc::socklen_t;
    // SAFETY: our storage.
    let r = unsafe {
        if peer {
            libc::getpeername(fd(s), &raw mut ss as *mut _, &mut sl)
        } else {
            libc::getsockname(fd(s), &raw mut ss as *mut _, &mut sl)
        }
    };
    if r < 0 {
        return fail_errno();
    }
    if addr.is_null() || len.is_null() {
        return fail(WSAEFAULT);
    }
    if from_linux(&ss, sl, addr, len) { 0 } else { SOCKET_ERROR }
}

pub extern "win64" fn getsockname(s: Socket, addr: *mut u8, len: *mut i32) -> i32 {
    sock_name(s, addr, len, false)
}

pub extern "win64" fn getpeername(s: Socket, addr: *mut u8, len: *mut i32) -> i32 {
    sock_name(s, addr, len, true)
}

pub extern "win64" fn shutdown(s: Socket, how: i32) -> i32 {
    // SD_RECEIVE/SD_SEND/SD_BOTH are SHUT_RD/WR/RDWR.
    // SAFETY: plain syscall.
    check(unsafe { libc::shutdown(fd(s), how) } as isize)
}

/// Winsock `MSG_*` flags to Linux (MSG_WAITALL differs).
fn msg_flags(f: i32) -> i32 {
    (f & 0x7) | if f & 0x8 != 0 { libc::MSG_WAITALL } else { 0 }
}

pub extern "win64" fn recv(s: Socket, buf: *mut u8, len: i32, flags: i32) -> i32 {
    // SAFETY: the caller's buffer of `len` bytes.
    check(unsafe { libc::recv(fd(s), buf as *mut _, len.max(0) as usize, msg_flags(flags)) })
}

pub extern "win64" fn send(s: Socket, buf: *const u8, len: i32, flags: i32) -> i32 {
    // SAFETY: the caller's buffer of `len` bytes.
    check(unsafe { libc::send(fd(s), buf as *const _, len.max(0) as usize, msg_flags(flags) | libc::MSG_NOSIGNAL) })
}

pub extern "win64" fn recvfrom(s: Socket, buf: *mut u8, len: i32, flags: i32, from: *mut u8, fromlen: *mut i32) -> i32 {
    // SAFETY: zeroed POD.
    let mut ss: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    let mut sl = std::mem::size_of_val(&ss) as libc::socklen_t;
    // SAFETY: the caller's buffer; our storage.
    let r = unsafe { libc::recvfrom(fd(s), buf as *mut _, len.max(0) as usize, msg_flags(flags), &raw mut ss as *mut _, &mut sl) };
    if r < 0 {
        return fail_errno();
    }
    if !from.is_null() && sl > 0 && !from_linux(&ss, sl, from, fromlen) {
        return SOCKET_ERROR;
    }
    r as i32
}

fn socket_type(s: Socket) -> i32 {
    let mut t = 0i32;
    let mut l = 4 as libc::socklen_t;
    // SAFETY: our int.
    unsafe { libc::getsockopt(fd(s), libc::SOL_SOCKET, libc::SO_TYPE, &raw mut t as *mut _, &mut l) };
    t
}

/// A stream socket sends to the peer `connect` vetted, whatever `to` says.
pub extern "win64" fn sendto(s: Socket, buf: *const u8, len: i32, flags: i32, to: *const u8, tolen: i32) -> i32 {
    if to.is_null() || socket_type(s) == libc::SOCK_STREAM {
        return send(s, buf, len, flags);
    }
    if !reachable("network datagram blocked", to, tolen) {
        return SOCKET_ERROR;
    }
    let Some((ss, sl)) = to_linux(to, tolen) else { return fail(WSAEFAULT) };
    // SAFETY: the caller's buffer; a sockaddr of `sl` bytes.
    check(unsafe {
        libc::sendto(fd(s), buf as *const _, len.max(0) as usize, msg_flags(flags) | libc::MSG_NOSIGNAL, &raw const ss as *const _, sl)
    })
}

pub unsafe extern "win64" fn ioctlsocket(s: Socket, cmd: i32, arg: *mut u32) -> i32 {
    if arg.is_null() {
        return fail(WSAEFAULT);
    }
    match cmd {
        FIONBIO => {
            // SAFETY: plain fcntl; the caller's argument.
            unsafe {
                let fl = libc::fcntl(fd(s), libc::F_GETFL);
                if fl < 0 {
                    return fail_errno();
                }
                let fl = if *arg != 0 { fl | libc::O_NONBLOCK } else { fl & !libc::O_NONBLOCK };
                check(libc::fcntl(fd(s), libc::F_SETFL, fl) as isize).min(0)
            }
        }
        FIONREAD | SIOCATMARK => {
            let mut n = 0i32;
            let req = if cmd == FIONREAD { libc::FIONREAD } else { 0x8905 /* SIOCATMARK */ };
            // SAFETY: our int.
            if unsafe { libc::ioctl(fd(s), req, &mut n) } < 0 {
                return fail_errno();
            }
            // SAFETY: the caller's u_long.
            unsafe { *arg = n as u32 };
            0
        }
        _ => fail(WSAEINVAL),
    }
}

/// A Winsock socket option as Linux's: `(level, name)`, or `None`.
fn sockopt(level: i32, name: i32) -> Option<(i32, i32)> {
    let o = match (level, name) {
        (0xffff, 0x4) => (libc::SOL_SOCKET, libc::SO_REUSEADDR),
        (0xffff, 0x8) => (libc::SOL_SOCKET, libc::SO_KEEPALIVE),
        (0xffff, 0x20) => (libc::SOL_SOCKET, libc::SO_BROADCAST),
        (0xffff, 0x80) => (libc::SOL_SOCKET, libc::SO_LINGER),
        (0xffff, 0x100) => (libc::SOL_SOCKET, libc::SO_OOBINLINE),
        (0xffff, 0x1001) => (libc::SOL_SOCKET, libc::SO_SNDBUF),
        (0xffff, 0x1002) => (libc::SOL_SOCKET, libc::SO_RCVBUF),
        (0xffff, 0x1005) => (libc::SOL_SOCKET, libc::SO_SNDTIMEO),
        (0xffff, 0x1006) => (libc::SOL_SOCKET, libc::SO_RCVTIMEO),
        (0xffff, 0x1007) => (libc::SOL_SOCKET, libc::SO_ERROR),
        (0xffff, 0x1008) => (libc::SOL_SOCKET, libc::SO_TYPE),
        (0xffff, 0x0002) => (libc::SOL_SOCKET, libc::SO_ACCEPTCONN),
        (6, 1) => (libc::IPPROTO_TCP, libc::TCP_NODELAY),
        (0, 4) => (libc::IPPROTO_IP, libc::IP_TTL),
        (0, 3) => (libc::IPPROTO_IP, libc::IP_TOS),
        (41, 27) => (libc::IPPROTO_IPV6, libc::IPV6_V6ONLY),
        _ => return None,
    };
    Some(o)
}

pub unsafe extern "win64" fn setsockopt(s: Socket, level: i32, name: i32, val: *const u8, len: i32) -> i32 {
    // SO_EXCLUSIVEADDRUSE (~SO_REUSEADDR) and SO_DONTLINGER: nothing to do on Linux.
    if level == 0xffff && (name == !4 || name == !0x80) {
        return 0;
    }
    let Some((lvl, opt)) = sockopt(level, name) else {
        once("setsockopt: unsupported option", format!("{level:#x}/{name:#x}"));
        return fail(WSAENOPROTOOPT);
    };
    if val.is_null() || len < 1 {
        return fail(WSAEFAULT);
    }
    // SAFETY: the caller's value of `len` bytes (BOOLs may come as one byte).
    let int = unsafe { if len >= 4 { (val as *const i32).read_unaligned() } else { *val as i32 } };
    // SAFETY: syscalls on our own buffers.
    let r = unsafe {
        if opt == libc::SO_LINGER && lvl == libc::SOL_SOCKET {
            if len < 4 {
                return fail(WSAEFAULT);
            }
            let l = libc::linger { l_onoff: (int & 0xffff) as u16 as i32, l_linger: (int >> 16) as u16 as i32 };
            libc::setsockopt(fd(s), lvl, opt, &raw const l as *const _, std::mem::size_of_val(&l) as u32)
        } else if lvl == libc::SOL_SOCKET && (opt == libc::SO_RCVTIMEO || opt == libc::SO_SNDTIMEO) {
            let ms = int as u32;
            let tv = libc::timeval { tv_sec: (ms / 1000) as _, tv_usec: ((ms % 1000) * 1000) as _ };
            libc::setsockopt(fd(s), lvl, opt, &raw const tv as *const _, std::mem::size_of_val(&tv) as u32)
        } else {
            libc::setsockopt(fd(s), lvl, opt, &raw const int as *const _, 4)
        }
    };
    check(r as isize)
}

pub unsafe extern "win64" fn getsockopt(s: Socket, level: i32, name: i32, val: *mut u8, len: *mut i32) -> i32 {
    let Some((lvl, opt)) = sockopt(level, name) else {
        once("getsockopt: unsupported option", format!("{level:#x}/{name:#x}"));
        return fail(WSAENOPROTOOPT);
    };
    // SAFETY: the caller's length.
    if val.is_null() || len.is_null() || unsafe { *len } < 1 {
        return fail(WSAEFAULT);
    }
    let mut buf = [0u8; 16];
    let mut bl = buf.len() as libc::socklen_t;
    // SAFETY: our buffer.
    if unsafe { libc::getsockopt(fd(s), lvl, opt, buf.as_mut_ptr() as *mut _, &mut bl) } < 0 {
        return fail_errno();
    }
    let int = i32::from_ne_bytes(buf[..4].try_into().unwrap());
    let out: u32 = if lvl == libc::SOL_SOCKET && opt == libc::SO_LINGER {
        let l = i32::from_ne_bytes(buf[4..8].try_into().unwrap());
        (int != 0) as u32 | ((l as u32 & 0xffff) << 16)
    } else if lvl == libc::SOL_SOCKET && (opt == libc::SO_RCVTIMEO || opt == libc::SO_SNDTIMEO) {
        let sec = i64::from_ne_bytes(buf[..8].try_into().unwrap());
        let usec = i64::from_ne_bytes(buf[8..16].try_into().unwrap());
        (sec * 1000 + usec / 1000) as u32
    } else if lvl == libc::SOL_SOCKET && opt == libc::SO_ERROR {
        if int == 0 { 0 } else { wsa_from_errno(int) as u32 }
    } else {
        int as u32
    };
    // SAFETY: the caller's buffer of `*len` bytes; a BOOL may be asked as one byte.
    unsafe {
        if *len >= 4 {
            (val as *mut u32).write_unaligned(out);
            *len = 4;
        } else {
            *val = out as u8;
            *len = 1;
        }
    }
    0
}

// --- select ------------------------------------------------------------------------

/// Winsock's `fd_set`: a count, then up to 64 sockets.
#[repr(C)]
pub struct FdSet {
    pub count: u32,
    pub sockets: [Socket; 64],
}

unsafe fn set_list(set: *const FdSet) -> Vec<Socket> {
    if set.is_null() {
        return Vec::new();
    }
    // SAFETY: the caller's fd_set.
    let s = unsafe { &*set };
    s.sockets[..(s.count as usize).min(64)].to_vec()
}

/// `select` on `poll`: readable is input, hang-up or error (Winsock reports
/// a closed or failed socket as readable); writable is output without an
/// error; "except" is urgent data or an error (a failed `connect`).
pub unsafe extern "win64" fn select(_n: i32, rd: *mut FdSet, wr: *mut FdSet, ex: *mut FdSet, timeout: *const [i32; 2]) -> i32 {
    // SAFETY: the caller's sets (or null).
    let sets = unsafe { [set_list(rd), set_list(wr), set_list(ex)] };
    let mut polls: Vec<libc::pollfd> = Vec::new();
    for (i, list) in sets.iter().enumerate() {
        let ev = [libc::POLLIN, libc::POLLOUT, libc::POLLPRI][i];
        for &s in list {
            match polls.iter_mut().find(|p| p.fd == fd(s)) {
                Some(p) => p.events |= ev,
                None => polls.push(libc::pollfd { fd: fd(s), events: ev, revents: 0 }),
            }
        }
    }
    if polls.is_empty() {
        return fail(WSAEINVAL);
    }
    let ms = if timeout.is_null() {
        -1
    } else {
        // SAFETY: the caller's timeval.
        let [sec, usec] = unsafe { *timeout };
        (sec.max(0) as i64 * 1000 + (usec.max(0) as i64 + 999) / 1000).min(i32::MAX as i64) as i32
    };
    let r = loop {
        // SAFETY: our pollfds.
        let r = unsafe { libc::poll(polls.as_mut_ptr(), polls.len() as _, ms) };
        if r < 0 && errno() == libc::EINTR && ms < 0 {
            continue;
        }
        break r;
    };
    if r < 0 {
        return fail_errno();
    }
    if polls.iter().any(|p| p.revents & libc::POLLNVAL != 0) {
        return fail(WSAENOTSOCK);
    }
    let mut total = 0;
    for (i, set) in [rd, wr, ex].into_iter().enumerate() {
        if set.is_null() {
            continue;
        }
        let keep: Vec<Socket> = sets[i]
            .iter()
            .copied()
            .filter(|&s| {
                let rev = polls.iter().find(|p| p.fd == fd(s)).map_or(0, |p| p.revents);
                match i {
                    0 => rev & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0,
                    1 => rev & libc::POLLOUT != 0 && rev & libc::POLLERR == 0,
                    _ => rev & (libc::POLLPRI | libc::POLLERR) != 0,
                }
            })
            .collect();
        total += keep.len() as i32;
        // SAFETY: the caller's fd_set.
        unsafe {
            (*set).count = keep.len() as u32;
            (&mut (*set).sockets)[..keep.len()].copy_from_slice(&keep);
        }
    }
    total
}

pub unsafe extern "win64" fn __WSAFDIsSet(s: Socket, set: *const FdSet) -> i32 {
    // SAFETY: the caller's fd_set.
    unsafe { set_list(set) }.contains(&s) as i32
}

// --- Names -------------------------------------------------------------------------

pub unsafe extern "win64" fn inet_addr(cp: *const u8) -> u32 {
    // Dotted quads only (not the old one- to three-part forms).
    match ansi_opt(cp).and_then(|s| s.trim().parse::<Ipv4Addr>().ok()) {
        Some(ip) => u32::from_ne_bytes(ip.octets()),
        None => u32::MAX,
    }
}

thread_local! {
    static NTOA: RefCell<[u8; 16]> = const { RefCell::new([0; 16]) };
    /// The thread's `hostent` and what it points at.
    static HOSTENT: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

pub extern "win64" fn inet_ntoa(a: u32) -> *const u8 {
    let s = Ipv4Addr::from(u32::from_be(a)).to_string();
    NTOA.with(|b| {
        let mut b = b.borrow_mut();
        b.fill(0);
        b[..s.len()].copy_from_slice(s.as_bytes());
        b.as_ptr()
    })
}

pub unsafe extern "win64" fn gethostname(name: *mut u8, len: i32) -> i32 {
    if name.is_null() || len <= 0 {
        return fail(WSAEFAULT);
    }
    // SAFETY: the caller's buffer of `len` bytes.
    if unsafe { xl_nt::k32::put_ansi(&host_name(), name, len as usize) }.1 { 0 } else { fail(WSAEFAULT) }
}

/// A `hostent` in thread storage: `{name, aliases, i16 type, i16 length,
/// addr_list}` then the lists, the address and the name.
pub unsafe extern "win64" fn gethostbyname(name: *const u8) -> *const u8 {
    let n = ansi_opt(name).unwrap_or_default();
    let ip = match resolve_local(&n) {
        None => return std::ptr::null(),
        Some(None) => Ipv4Addr::LOCALHOST,
        Some(Some(IpAddr::V4(ip))) => ip,
        Some(Some(IpAddr::V6(_))) => {
            set_last_error(WSAHOST_NOT_FOUND as u32);
            return std::ptr::null();
        }
    };
    let shown = if n.is_empty() { host_name() } else { n };
    HOSTENT.with(|h| {
        let mut h = h.borrow_mut();
        // hostent (4 words), aliases [null], addr_list [addr, null], addr, name.
        h.clear();
        h.resize(9 + shown.len() / 8 + 1, 0);
        let base = h.as_mut_ptr() as u64;
        h[0] = base + 8 * 9; // name
        h[1] = base + 8 * 4; // aliases
        h[2] = AF_INET as u64 | (4 << 16);
        h[3] = base + 8 * 6; // addr_list
        h[4] = 0;
        h[6] = base + 8 * 8;
        h[7] = 0;
        h[8] = u32::from_ne_bytes(ip.octets()) as u64;
        // SAFETY: the name fits the words reserved for it (NUL from the zeroing).
        unsafe { std::ptr::copy_nonoverlapping(shown.as_ptr(), (base + 8 * 9) as *mut u8, shown.len()) };
        base as *const u8
    })
}

/// Windows `ADDRINFOA`.
#[repr(C)]
pub struct AddrInfo {
    pub ai_flags: i32,
    pub ai_family: i32,
    pub ai_socktype: i32,
    pub ai_protocol: i32,
    pub ai_addrlen: usize,
    pub ai_canonname: *mut u8,
    pub ai_addr: *mut u8,
    pub ai_next: *mut AddrInfo,
}

fn wsa_from_eai(e: i32) -> i32 {
    match e {
        libc::EAI_NONAME | libc::EAI_NODATA => WSAHOST_NOT_FOUND,
        libc::EAI_SERVICE => WSATYPE_NOT_FOUND,
        libc::EAI_FAMILY => WSAEAFNOSUPPORT,
        libc::EAI_SOCKTYPE => WSAESOCKTNOSUPPORT,
        libc::EAI_AGAIN => WSATRY_AGAIN,
        libc::EAI_MEMORY => 8,
        libc::EAI_FAIL => WSANO_RECOVERY,
        _ => WSAEINVAL,
    }
}

/// Never asks DNS: the node is rewritten to a numeric literal first.
pub unsafe extern "win64" fn getaddrinfo(node: *const u8, service: *const u8, hints: *const AddrInfo, res: *mut *mut AddrInfo) -> i32 {
    if res.is_null() {
        set_last_error(WSAEINVAL as u32);
        return WSAEINVAL;
    }
    // SAFETY: the caller's out slot.
    unsafe { *res = std::ptr::null_mut() };
    // SAFETY: the caller's hints or null.
    let h = unsafe { hints.as_ref() };
    let (wflags, wfam) = h.map_or((0, 0), |h| (h.ai_flags, h.ai_family));
    let family = match wfam as u16 {
        AF_INET6 => libc::AF_INET6,
        AF_INET => libc::AF_INET,
        0 => libc::AF_UNSPEC,
        _ => {
            set_last_error(WSAEAFNOSUPPORT as u32);
            return WSAEAFNOSUPPORT;
        }
    };
    let name = ansi_opt(node);
    let literal = match name.as_deref() {
        None => None,
        Some(n) => match resolve_local(n) {
            None => return WSAHOST_NOT_FOUND,
            Some(Some(ip)) => Some(ip.to_string()),
            Some(None) => Some(if family == libc::AF_INET6 { "::1".to_string() } else { "127.0.0.1".to_string() }),
        },
    };
    // Windows AI_* to Linux: PASSIVE, CANONNAME and NUMERICHOST agree.
    let mut lflags = (wflags & 0x7) | libc::AI_NUMERICHOST;
    if wflags & 0x8 != 0 {
        lflags |= libc::AI_NUMERICSERV;
    }
    if wflags & 0x800 != 0 {
        lflags |= libc::AI_V4MAPPED;
    }
    if wflags & 0x100 != 0 {
        lflags |= libc::AI_ALL;
    }
    if literal.is_none() {
        lflags &= !libc::AI_NUMERICHOST;
    }
    // SAFETY: zeroed POD.
    let mut lh: libc::addrinfo = unsafe { std::mem::zeroed() };
    lh.ai_flags = lflags;
    lh.ai_family = family;
    lh.ai_socktype = h.map_or(0, |h| h.ai_socktype);
    lh.ai_protocol = h.map_or(0, |h| h.ai_protocol);
    let cnode = literal.map(|s| std::ffi::CString::new(s).unwrap());
    let mut out: *mut libc::addrinfo = std::ptr::null_mut();
    // SAFETY: strings, hints and out slot of ours or the caller's.
    let r = unsafe {
        libc::getaddrinfo(cnode.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), service as *const _, &lh, &mut out)
    };
    if r != 0 {
        let e = wsa_from_eai(r);
        set_last_error(e as u32);
        return e;
    }
    // Copy into Windows nodes: one allocation each (node, sockaddr, name).
    let mut head: *mut AddrInfo = std::ptr::null_mut();
    let mut tail: *mut *mut AddrInfo = &mut head;
    let mut p = out;
    while !p.is_null() {
        // SAFETY: glibc's list.
        let a = unsafe { &*p };
        let canon = if a.ai_canonname.is_null() {
            None
        } else {
            // Without DNS the canonical name is the name asked for.
            Some(name.clone().unwrap_or_default())
        };
        let sz = std::mem::size_of::<AddrInfo>() + 128 + canon.as_ref().map_or(0, |c| c.len() + 1);
        // SAFETY: a fresh zeroed block for the node, the address and the name.
        unsafe {
            let n = libc::calloc(1, sz) as *mut AddrInfo;
            let sa = (n as *mut u8).add(std::mem::size_of::<AddrInfo>());
            // SAFETY: zeroed POD.
            let mut ss: libc::sockaddr_storage = std::mem::zeroed();
            let al = (a.ai_addrlen as usize).min(128);
            std::ptr::copy_nonoverlapping(a.ai_addr as *const u8, &raw mut ss as *mut u8, al);
            let mut wl = 128i32;
            from_linux(&ss, al as u32, sa, &mut wl);
            let wf = if a.ai_family == libc::AF_INET6 { AF_INET6 as i32 } else { a.ai_family };
            *n = AddrInfo {
                ai_flags: wflags,
                ai_family: wf,
                ai_socktype: a.ai_socktype,
                ai_protocol: a.ai_protocol,
                ai_addrlen: wl as usize,
                ai_canonname: std::ptr::null_mut(),
                ai_addr: sa,
                ai_next: std::ptr::null_mut(),
            };
            if let Some(c) = &canon {
                let cp = sa.add(128);
                std::ptr::copy_nonoverlapping(c.as_ptr(), cp, c.len());
                (*n).ai_canonname = cp;
            }
            *tail = n;
            tail = &mut (*n).ai_next;
        }
        p = a.ai_next;
    }
    // SAFETY: glibc's list, done with; the caller's out slot.
    unsafe {
        libc::freeaddrinfo(out);
        *res = head;
    }
    0
}

pub unsafe extern "win64" fn freeaddrinfo(mut p: *mut AddrInfo) {
    while !p.is_null() {
        // SAFETY: a node of ours (one block each).
        unsafe {
            let next = (*p).ai_next;
            libc::free(p as *mut _);
            p = next;
        }
    }
}

/// Numeric always; loopback may be named `localhost`; other addresses
/// fail if a name is required (no network to ask).
pub unsafe extern "win64" fn getnameinfo(sa: *const u8, salen: i32, host: *mut u8, hostlen: u32, serv: *mut u8, servlen: u32, flags: i32) -> i32 {
    let err = |e: i32| {
        set_last_error(e as u32);
        e
    };
    let Some(addr) = socket_addr(sa, salen) else { return err(WSAEAFNOSUPPORT) };
    if !host.is_null() && hostlen > 0 {
        let numeric = flags & 0x2 != 0;
        let text = if !numeric && loopback(addr.ip()) {
            "localhost".to_string()
        } else if !numeric && flags & 0x4 != 0 {
            once("network reverse lookup blocked", addr.ip().to_string());
            return err(WSAHOST_NOT_FOUND);
        } else {
            addr.ip().to_string()
        };
        // SAFETY: the caller's buffer.
        if !unsafe { xl_nt::k32::put_ansi(&text, host, hostlen as usize) }.1 {
            return err(WSAEFAULT);
        }
    }
    if !serv.is_null() && servlen > 0 {
        // SAFETY: the caller's buffer.
        if !unsafe { xl_nt::k32::put_ansi(&addr.port().to_string(), serv, servlen as usize) }.1 {
            return err(WSAEFAULT);
        }
    }
    0
}

pub fn exports() -> Vec<xl_nt::exports::Export> {
    let mut v = crate::ex!(
        accept, bind, closesocket, connect, getpeername, getsockname, getsockopt, htonl, htons, ioctlsocket,
        inet_addr, inet_ntoa, listen, ntohl, ntohs, recv, recvfrom, select, send, sendto, setsockopt, shutdown,
        socket, gethostbyname, gethostname, WSAGetLastError, WSASetLastError, WSAStartup, WSACleanup,
        __WSAFDIsSet, getaddrinfo, freeaddrinfo, getnameinfo,
    );
    // The classic Winsock ordinals (wsock32 / ws2_32 .def).
    let ord: [(&'static str, &'static str); 30] = [
        ("#1", "accept"), ("#2", "bind"), ("#3", "closesocket"), ("#4", "connect"), ("#5", "getpeername"),
        ("#6", "getsockname"), ("#7", "getsockopt"), ("#8", "htonl"), ("#9", "htons"), ("#10", "ioctlsocket"),
        ("#11", "inet_addr"), ("#12", "inet_ntoa"), ("#13", "listen"), ("#14", "ntohl"), ("#15", "ntohs"),
        ("#16", "recv"), ("#17", "recvfrom"), ("#18", "select"), ("#19", "send"), ("#20", "sendto"),
        ("#21", "setsockopt"), ("#22", "shutdown"), ("#23", "socket"), ("#52", "gethostbyname"),
        ("#57", "gethostname"), ("#111", "WSAGetLastError"), ("#112", "WSASetLastError"), ("#115", "WSAStartup"),
        ("#116", "WSACleanup"), ("#151", "__WSAFDIsSet"),
    ];
    let by_name: std::collections::HashMap<_, _> = v.iter().copied().collect();
    for (o, n) in ord {
        v.push((o, by_name[n]));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v4(ip: [u8; 4], port: u16) -> [u8; 16] {
        let mut a = [0u8; 16];
        a[..2].copy_from_slice(&AF_INET.to_le_bytes());
        a[2..4].copy_from_slice(&port.to_be_bytes());
        a[4..8].copy_from_slice(&ip);
        a
    }

    fn port_of(s: Socket) -> u16 {
        let mut a = [0u8; 16];
        let mut l = 16;
        assert_eq!(getsockname(s, a.as_mut_ptr(), &mut l), 0);
        assert_eq!(u16::from_le_bytes([a[0], a[1]]), AF_INET);
        u16::from_be_bytes([a[2], a[3]])
    }

    #[test]
    fn tcp_echo_over_loopback() {
        let l = socket(AF_INET as i32, 1, 6);
        assert_ne!(l, INVALID_SOCKET);
        // Binding to 0.0.0.0 is narrowed to loopback.
        let any = v4([0, 0, 0, 0], 0);
        assert_eq!(bind(l, any.as_ptr(), 16), 0);
        let mut a = [0u8; 16];
        let mut al = 16;
        assert_eq!(getsockname(l, a.as_mut_ptr(), &mut al), 0);
        assert_eq!(&a[4..8], &[127, 0, 0, 1]);
        assert_eq!(listen(l, 4), 0);
        let port = port_of(l);

        let c = socket(AF_INET as i32, 1, 0);
        let to = v4([127, 0, 0, 1], port);
        assert_eq!(connect(c, to.as_ptr(), 16), 0);
        let mut peer = [0u8; 16];
        let mut pl = 16;
        let srv = accept(l, peer.as_mut_ptr(), &mut pl);
        assert_ne!(srv, INVALID_SOCKET);
        assert_eq!(pl, 16);
        assert_eq!(&peer[4..8], &[127, 0, 0, 1]);

        assert_eq!(send(c, b"ping".as_ptr(), 4, 0), 4);
        let mut buf = [0u8; 8];
        assert_eq!(recv(srv, buf.as_mut_ptr(), 8, 0), 4);
        assert_eq!(send(srv, buf.as_ptr(), 4, 0), 4);
        let mut back = [0u8; 8];
        assert_eq!(recv(c, back.as_mut_ptr(), 8, 0), 4);
        assert_eq!(&back[..4], b"ping");

        // Non-blocking: an empty socket would block.
        let mut one = 1u32;
        // SAFETY: our argument.
        assert_eq!(unsafe { ioctlsocket(c, FIONBIO, &mut one) }, 0);
        assert_eq!(recv(c, back.as_mut_ptr(), 8, 0), SOCKET_ERROR);
        assert_eq!(WSAGetLastError(), WSAEWOULDBLOCK);

        // Options through the Windows numbers.
        let yes = 1i32;
        // SAFETY: our buffers.
        unsafe {
            assert_eq!(setsockopt(c, 6, 1, &raw const yes as *const u8, 4), 0);
            let (mut v, mut l) = (0i32, 4i32);
            assert_eq!(getsockopt(c, 6, 1, &raw mut v as *mut u8, &mut l), 0);
            assert_ne!(v, 0);
            assert_eq!(getsockopt(c, 0xffff, 0x1008, &raw mut v as *mut u8, &mut l), 0);
            assert_eq!(v, 1);
            let ms = 1500u32;
            assert_eq!(setsockopt(c, 0xffff, 0x1006, &raw const ms as *const u8, 4), 0);
            assert_eq!(getsockopt(c, 0xffff, 0x1006, &raw mut v as *mut u8, &mut l), 0);
            assert_eq!(v, 1500);
        }
        for s in [c, srv, l] {
            assert_eq!(closesocket(s), 0);
        }
    }

    #[test]
    fn connect_off_the_machine_is_unreachable() {
        let c = socket(AF_INET as i32, 1, 6);
        let away = v4([8, 8, 8, 8], 53);
        assert_eq!(connect(c, away.as_ptr(), 16), SOCKET_ERROR);
        assert_eq!(WSAGetLastError(), WSAENETUNREACH);
        let u = socket(AF_INET as i32, 2, 17);
        assert_eq!(sendto(u, b"x".as_ptr(), 1, 0, away.as_ptr(), 16), SOCKET_ERROR);
        assert_eq!(WSAGetLastError(), WSAENETUNREACH);
        let other = v4([192, 0, 2, 1], 0);
        assert_eq!(bind(u, other.as_ptr(), 16), SOCKET_ERROR);
        assert_eq!(WSAGetLastError(), WSAEADDRNOTAVAIL);
        closesocket(c);
        closesocket(u);
    }

    #[test]
    fn addrinfo_layout_and_lookups() {
        assert_eq!(std::mem::size_of::<AddrInfo>(), 48);
        assert_eq!(std::mem::offset_of!(AddrInfo, ai_addrlen), 16);
        assert_eq!(std::mem::offset_of!(AddrInfo, ai_canonname), 24);
        assert_eq!(std::mem::offset_of!(AddrInfo, ai_addr), 32);
        assert_eq!(std::mem::offset_of!(AddrInfo, ai_next), 40);
        let hints = AddrInfo {
            ai_flags: 2, // AI_CANONNAME
            ai_family: AF_INET as i32,
            ai_socktype: 1,
            ai_protocol: 0,
            ai_addrlen: 0,
            ai_canonname: std::ptr::null_mut(),
            ai_addr: std::ptr::null_mut(),
            ai_next: std::ptr::null_mut(),
        };
        let mut res = std::ptr::null_mut();
        // SAFETY: our strings and slots.
        unsafe {
            assert_eq!(getaddrinfo(c"localhost".as_ptr() as _, c"8080".as_ptr() as _, &hints, &mut res), 0);
            let a = &*res;
            assert_eq!(a.ai_family, AF_INET as i32);
            assert_eq!(a.ai_socktype, 1);
            assert_eq!(a.ai_addrlen, 16);
            let sa = socket_addr(a.ai_addr, 16).unwrap();
            assert_eq!(sa, "127.0.0.1:8080".parse().unwrap());
            assert_eq!(xl_nt::k32::astr(a.ai_canonname), "localhost");
            freeaddrinfo(res);

            let h6 = AddrInfo { ai_family: AF_INET6 as i32, ai_flags: 0, ..hints };
            assert_eq!(getaddrinfo(c"::1".as_ptr() as _, std::ptr::null(), &h6, &mut res), 0);
            assert_eq!((*res).ai_family, AF_INET6 as i32);
            assert_eq!((*res).ai_addrlen, 28);
            assert_eq!(u16::from_le_bytes([*(*res).ai_addr, *(*res).ai_addr.add(1)]), AF_INET6);
            freeaddrinfo(res);

            res = std::ptr::dangling_mut();
            assert_eq!(getaddrinfo(c"example.com".as_ptr() as _, std::ptr::null(), std::ptr::null(), &mut res), WSAHOST_NOT_FOUND);
            assert!(res.is_null());
            assert_eq!(WSAGetLastError(), WSAHOST_NOT_FOUND);

            assert!(gethostbyname(c"example.com".as_ptr() as _).is_null());
            let h = gethostbyname(c"localhost".as_ptr() as _) as *const u64;
            assert!(!h.is_null());
            assert_eq!(*(h.add(2) as *const i16), AF_INET as i16);
            let addr = **(*h.add(3) as *const *const [u8; 4]);
            assert_eq!(addr, [127, 0, 0, 1]);

            let mut host = [0u8; 64];
            let sa = v4([192, 0, 2, 7], 80);
            assert_eq!(getnameinfo(sa.as_ptr(), 16, host.as_mut_ptr(), 64, std::ptr::null_mut(), 0, 0), 0);
            assert_eq!(xl_nt::k32::astr(host.as_ptr()), "192.0.2.7");
            assert_eq!(getnameinfo(sa.as_ptr(), 16, host.as_mut_ptr(), 64, std::ptr::null_mut(), 0, 4), WSAHOST_NOT_FOUND);
            assert_eq!(inet_addr(c"127.0.0.1".as_ptr() as _), u32::from_ne_bytes([127, 0, 0, 1]));
        }
    }

    #[test]
    fn select_translates_fd_sets() {
        let u1 = socket(AF_INET as i32, 2, 17);
        let u2 = socket(AF_INET as i32, 2, 17);
        let lo = v4([127, 0, 0, 1], 0);
        assert_eq!(bind(u1, lo.as_ptr(), 16), 0);
        assert_eq!(bind(u2, lo.as_ptr(), 16), 0);
        let mut rd = FdSet { count: 2, sockets: [0; 64] };
        rd.sockets[0] = u1;
        rd.sockets[1] = u2;
        let zero = [0i32, 0];
        // SAFETY: our sets.
        unsafe {
            // Nothing to read yet.
            assert_eq!(select(0, &mut rd, std::ptr::null_mut(), std::ptr::null_mut(), &zero), 0);
            assert_eq!(rd.count, 0);
            let to = v4([127, 0, 0, 1], port_of(u2));
            assert_eq!(sendto(u1, b"hi".as_ptr(), 2, 0, to.as_ptr(), 16), 2);
            rd = FdSet { count: 2, sockets: [0; 64] };
            rd.sockets[0] = u1;
            rd.sockets[1] = u2;
            let mut wr = FdSet { count: 1, sockets: [0; 64] };
            wr.sockets[0] = u1;
            let second = [1i32, 0];
            assert_eq!(select(0, &mut rd, &mut wr, std::ptr::null_mut(), &second), 2);
            assert_eq!(rd.count, 1);
            assert_eq!(rd.sockets[0], u2);
            assert_eq!(__WSAFDIsSet(u2, &rd), 1);
            assert_eq!(__WSAFDIsSet(u1, &rd), 0);
            assert_eq!(wr.count, 1);
            let mut from = [0u8; 16];
            let mut fl = 16;
            let mut b = [0u8; 4];
            assert_eq!(recvfrom(u2, b.as_mut_ptr(), 4, 0, from.as_mut_ptr(), &mut fl), 2);
            assert_eq!(&from[4..8], &[127, 0, 0, 1]);
        }
        closesocket(u1);
        closesocket(u2);
    }

    #[test]
    fn startup_and_ordinals() {
        let mut d = [0u8; 408];
        // SAFETY: our buffer.
        assert_eq!(unsafe { WSAStartup(0x0202, d.as_mut_ptr()) }, 0);
        assert_eq!(u16::from_le_bytes([d[0], d[1]]), 0x0202);
        let e = exports();
        let get = |n: &str| e.iter().find(|x| x.0 == n).unwrap().1;
        assert_eq!(get("#23"), get("socket"));
        assert_eq!(get("#151"), get("__WSAFDIsSet"));
        assert_eq!(get("#115"), get("WSAStartup"));
        assert_eq!(htons(0x1234), 0x3412);
    }
}
