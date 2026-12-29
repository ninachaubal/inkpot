//! A small HTTP/1.1 server side, hand-rolled on std::net (no HTTP crate): one request per connection
//! (`Connection: close` on every response), bodies by Content-Length or chunked, `Expect:
//! 100-continue` answered, and Server-Sent Events written as they come, the body ending when the
//! connection closes. `peer_closed` tells a waiting handler that its client has gone, so a queued or
//! running generation can be cancelled.

use std::io::{self, Read, Write};
use std::net::TcpStream;

pub struct Request {
    pub method: String,
    /// The path without its query string.
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

#[derive(Debug)]
pub enum HttpError {
    /// The client closed before sending a request.
    Closed,
    Bad(u16, String),
    Io(io::Error),
}

impl From<io::Error> for HttpError {
    fn from(e: io::Error) -> HttpError {
        HttpError::Io(e)
    }
}

const MAX_HEAD: usize = 64 << 10;

fn find(h: &[u8], pat: &[u8]) -> Option<usize> {
    h.windows(pat.len()).position(|w| w == pat)
}

/// Read one request. `max_body` bounds the body (413 past it).
pub fn read_request(s: &mut TcpStream, max_body: usize) -> Result<Request, HttpError> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return Err(HttpError::Bad(431, "request head too large".into()));
        }
        let n = s.read(&mut tmp)?;
        if n == 0 {
            return Err(if buf.is_empty() { HttpError::Closed } else { HttpError::Bad(400, "truncated request head".into()) });
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| HttpError::Bad(400, "request head is not UTF-8".into()))?;
    let mut lines = head.split("\r\n");
    let start = lines.next().unwrap_or_default();
    let mut parts = start.split(' ');
    let (method, target, version) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
    if method.is_empty() || !target.starts_with('/') || !version.starts_with("HTTP/1.") {
        return Err(HttpError::Bad(400, format!("bad request line {start:?}")));
    }
    let mut headers = Vec::new();
    for l in lines {
        let (k, v) = l.split_once(':').ok_or_else(|| HttpError::Bad(400, format!("bad header line {l:?}")))?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    let mut req = Request { method: method.to_string(), path: target.split('?').next().unwrap_or("/").to_string(), headers, body: vec![] };
    let mut rest = buf[head_end + 4..].to_vec();
    if req.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let chunked = req.header("transfer-encoding").is_some_and(|t| t.to_ascii_lowercase().contains("chunked"));
    if chunked {
        req.body = read_chunked(s, &mut rest, max_body)?;
    } else if let Some(cl) = req.header("content-length") {
        let n: usize = cl.parse().map_err(|_| HttpError::Bad(400, format!("bad Content-Length {cl:?}")))?;
        if n > max_body {
            return Err(HttpError::Bad(413, format!("body of {n} bytes is over the {max_body}-byte limit")));
        }
        while rest.len() < n {
            let k = s.read(&mut tmp)?;
            if k == 0 {
                return Err(HttpError::Bad(400, "truncated body".into()));
            }
            rest.extend_from_slice(&tmp[..k]);
        }
        rest.truncate(n);
        req.body = rest;
    }
    Ok(req)
}

fn read_chunked(s: &mut TcpStream, buf: &mut Vec<u8>, max_body: usize) -> Result<Vec<u8>, HttpError> {
    let mut body = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut fill = |buf: &mut Vec<u8>, need: usize| -> Result<(), HttpError> {
        while buf.len() < need {
            let k = s.read(&mut tmp)?;
            if k == 0 {
                return Err(HttpError::Bad(400, "truncated chunked body".into()));
            }
            buf.extend_from_slice(&tmp[..k]);
        }
        Ok(())
    };
    loop {
        let line_end = loop {
            if let Some(i) = find(buf, b"\r\n") {
                break i;
            }
            let need = buf.len() + 1;
            fill(buf, need)?;
        };
        let size_s = std::str::from_utf8(&buf[..line_end]).unwrap_or("").split(';').next().unwrap_or("").trim().to_string();
        let size = usize::from_str_radix(&size_s, 16).map_err(|_| HttpError::Bad(400, format!("bad chunk size {size_s:?}")))?;
        buf.drain(..line_end + 2);
        if size == 0 {
            return Ok(body);
        }
        if body.len() + size > max_body {
            return Err(HttpError::Bad(413, format!("body over the {max_body}-byte limit")));
        }
        fill(buf, size + 2)?;
        body.extend_from_slice(&buf[..size]);
        buf.drain(..size + 2);
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

pub fn respond(s: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    s.flush()
}

pub fn respond_json(s: &mut TcpStream, status: u16, v: &serde_json::Value) -> io::Result<()> {
    respond(s, status, "application/json", serde_json::to_string(v).unwrap().as_bytes())
}

pub fn sse_head(s: &mut TcpStream) -> io::Result<()> {
    s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    s.flush()
}

pub fn sse(s: &mut TcpStream, data: &str) -> io::Result<()> {
    s.write_all(format!("data: {data}\n\n").as_bytes())?;
    s.flush()
}

/// The client has closed its end (or the connection broke). A client that sends more bytes is not
/// closed.
pub fn peer_closed(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return true;
    }
    let mut b = [0u8; 1];
    let r = s.peek(&mut b);
    let _ = s.set_nonblocking(false);
    match r {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn roundtrip(raw: &'static [u8]) -> Result<Request, HttpError> {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = l.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let mut c = TcpStream::connect(a).unwrap();
            c.write_all(raw).unwrap();
            let mut sink = Vec::new();
            let _ = c.read_to_end(&mut sink);
        });
        let (mut s, _) = l.accept().unwrap();
        let r = read_request(&mut s, 1 << 20);
        drop(s);
        t.join().unwrap();
        r
    }

    #[test]
    fn reads_content_length_and_chunked_bodies() {
        let r = roundtrip(b"POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\n\r\nhello").unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice()), ("POST", "/v1/chat/completions", &b"hello"[..]));
        let r = roundtrip(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x=y\r\nde\r\n0\r\n\r\n").unwrap();
        assert_eq!(r.body, b"abcde");
        assert!(matches!(roundtrip(b"GARBAGE\r\n\r\n"), Err(HttpError::Bad(400, _))));
        assert!(matches!(roundtrip(b"POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"), Err(HttpError::Bad(413, _))));
    }

    #[test]
    fn notices_a_closed_peer() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (s, _) = l.accept().unwrap();
        assert!(!peer_closed(&s));
        drop(c);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(peer_closed(&s));
    }
}
