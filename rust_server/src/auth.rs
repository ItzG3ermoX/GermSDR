//! Admin login. Same rules and token format as backend/auth.py, which explains
//! the reasoning; a login made on one server is valid on the other.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, Uri};
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

pub const COOKIE_NAME: &str = "germsdr_admin";
pub const SESSION_SECONDS: u64 = 30 * 24 * 3600;
pub const MIN_PASSWORD_LENGTH: usize = 8;
const MAX_ATTEMPTS: usize = 10;
const ATTEMPT_WINDOW: Duration = Duration::from_secs(60);
const PROXY_HEADERS: [&str; 5] = ["x-forwarded-for", "x-real-ip", "forwarded", "cf-connecting-ip", "via"];

#[derive(Debug, PartialEq)]
pub enum LoginError {
    WrongPassword,
    TooManyAttempts,
}

pub struct AdminAuth {
    password: String,
    key: [u8; 32],
    attempts: Mutex<HashMap<IpAddr, Vec<Instant>>>,
}

impl AdminAuth {
    pub fn new(password: String) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"germsdr-admin\0");
        hash.update(password.as_bytes());
        Self { password, key: hash.finalize().into(), attempts: Mutex::new(HashMap::new()) }
    }

    pub fn login_available(&self) -> bool {
        !self.password.is_empty()
    }

    pub fn is_admin(&self, peer: SocketAddr, headers: &HeaderMap) -> bool {
        if !self.login_available() {
            return is_local(peer, headers);
        }
        headers
            .get_all("cookie")
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(';'))
            .filter_map(|pair| pair.trim().split_once('='))
            .any(|(name, value)| name == COOKIE_NAME && self.valid_token(value))
    }

    /// Returns a session token for the right password.
    pub fn login(&self, peer: IpAddr, password: &str) -> Result<String, LoginError> {
        let now = Instant::now();
        {
            let mut all = self.attempts.lock().unwrap();
            all.retain(|_, tries| {
                tries.retain(|t| now.duration_since(*t) <= ATTEMPT_WINDOW);
                !tries.is_empty()
            });
            let tries = all.entry(peer).or_default();
            if tries.len() >= MAX_ATTEMPTS {
                return Err(LoginError::TooManyAttempts);
            }
            tries.push(now);
        }
        // Comparing MACs takes the same time wherever the passwords differ.
        let given = self.mac(password).finalize().into_bytes();
        if !self.login_available() || self.mac(&self.password).verify(&given).is_err() {
            return Err(LoginError::WrongPassword);
        }
        self.attempts.lock().unwrap().remove(&peer);
        Ok(self.sign(unix_now() + SESSION_SECONDS))
    }

    fn mac(&self, text: &str) -> Hmac<Sha256> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).expect("any key length works");
        mac.update(text.as_bytes());
        mac
    }

    fn sign(&self, expires: u64) -> String {
        let bytes = self.mac(&expires.to_string()).finalize().into_bytes();
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        format!("{expires}.{hex}")
    }

    fn valid_token(&self, token: &str) -> bool {
        let Some((expires, hex)) = token.split_once('.') else { return false };
        if hex.len() != 64 || !hex.is_ascii() {
            return false;
        }
        let bytes: Option<Vec<u8>> =
            (0..64).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok()).collect();
        let (Some(bytes), Ok(until)) = (bytes, expires.parse::<u64>()) else { return false };
        self.mac(expires).verify_slice(&bytes).is_ok() && until > unix_now()
    }
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// True for a browser on this very computer, addressed as localhost.
fn is_local(peer: SocketAddr, headers: &HeaderMap) -> bool {
    if !peer.ip().to_canonical().is_loopback() || PROXY_HEADERS.iter().any(|h| headers.contains_key(*h)) {
        return false;
    }
    let host = headers.get("host").and_then(|v| v.to_str().ok()).unwrap_or("");
    let name = host.parse::<Uri>().ok().and_then(|u| u.host().map(str::to_owned));
    if !matches!(name.as_deref(), Some("localhost" | "127.0.0.1" | "[::1]")) {
        return false;
    }
    match headers.get("origin") {
        None => true,
        Some(origin) => origin
            .to_str()
            .ok()
            .and_then(|o| o.parse::<Uri>().ok())
            .and_then(|u| u.authority().map(|a| a.as_str() == host))
            .unwrap_or(false),
    }
}

pub fn is_https(headers: &HeaderMap) -> bool {
    headers.get("x-forwarded-proto").is_some_and(|v| v == "https")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        pairs.iter().map(|(k, v)| (k.parse().unwrap(), v.parse().unwrap())).collect()
    }

    #[test]
    fn tokens_and_login() {
        let auth = AdminAuth::new("correct horse".into());
        let peer: SocketAddr = "192.168.0.5:5".parse().unwrap();
        assert_eq!(auth.login(peer.ip(), "wrong"), Err(LoginError::WrongPassword));
        let token = auth.login(peer.ip(), "correct horse").unwrap();
        assert!(auth.is_admin(peer, &headers(&[("cookie", &format!("a=b; {COOKIE_NAME}={token}"))])));
        assert!(!auth.is_admin(peer, &headers(&[])));
        assert!(!AdminAuth::new("another one".into()).valid_token(&token));
        assert!(!auth.valid_token(&auth.sign(unix_now() - 1)));
        for bad in ["", ".", "abc", "1.2", &format!("9{token}"), &format!("{token}0")] {
            assert!(!auth.valid_token(bad), "{bad}");
        }
        for _ in 0..MAX_ATTEMPTS {
            let _ = auth.login(peer.ip(), "guess");
        }
        assert_eq!(auth.login(peer.ip(), "correct horse"), Err(LoginError::TooManyAttempts));
    }

    #[test]
    fn token_matches_the_python_server() {
        // python: AdminAuth("correct horse")._sign(4102444800)
        assert_eq!(AdminAuth::new("correct horse".into()).sign(4_102_444_800), "4102444800.a33de0553ec5743c7cef025c853e1d3958ed4d0434535c857c35091a0a78deee");
    }

    #[test]
    fn without_password_only_localhost_has_control() {
        let auth = AdminAuth::new(String::new());
        let allowed = |peer: &str, h: &[(&'static str, &str)]| auth.is_admin(peer.parse().unwrap(), &headers(h));
        assert!(allowed("127.0.0.1:5", &[("host", "localhost:8080")]));
        assert!(allowed("[::1]:5", &[("host", "[::1]:8080"), ("origin", "http://[::1]:8080")]));
        assert!(!allowed("192.168.0.5:5", &[("host", "localhost:8080")]));
        assert!(!allowed("127.0.0.1:5", &[("host", "localhost:8080"), ("x-forwarded-for", "8.8.8.8")]));
        assert!(!allowed("127.0.0.1:5", &[("host", "evil.example:8080")]));
        assert!(!allowed("127.0.0.1:5", &[("host", "localhost:8080"), ("origin", "https://evil.example")]));
        assert!(!allowed("127.0.0.1:5", &[]));
    }
}
