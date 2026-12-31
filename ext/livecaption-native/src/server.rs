use crate::types::{CaptionEntry, NetworkInterfaceInfo};
use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use parking_lot::RwLock;
use serde::Serialize;
use std::collections::VecDeque;
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, broadcast, oneshot};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;

const VIEWER_HTML: &str = include_str!("../assets/viewer.html");

/// 單台主控電腦最大同時連線數上限（防止公開 Wi-Fi 連線洪泛耗盡資源）
const MAX_CONCURRENT_CONNECTIONS: usize = 128;
/// HTTP 標頭預覽與讀取逾時（防 Slowloris 佔用執行緒）
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(5);
/// WebSocket 握手與單筆推播逾時
const WS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const WS_SEND_TIMEOUT: Duration = Duration::from_secs(10);
/// 觀眾端僅單向接收字幕，限制傳入 WebSocket frame／訊息大小為 4 KB（防記憶體灌爆）
const WS_MAX_INCOMING_BYTES: usize = 4 * 1024;

const SECURITY_HEADERS: &str = "X-Content-Type-Options: nosniff\r\n\
X-Frame-Options: DENY\r\n\
Referrer-Policy: no-referrer\r\n\
Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self' ws: wss:; base-uri 'none'; frame-ancestors 'none'\r\n";

const FORBIDDEN_HTML: &str = "<!DOCTYPE html><html lang=\"zh-Hant\"><head><meta charset=\"UTF-8\" /><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\" /><title>需要掃描 QR Code</title><style>body{background:#0b0f17;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft JhengHei',sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:24px;text-align:center}.box{max-width:360px;background:#131a26;border:1px solid #243045;border-radius:14px;padding:24px;line-height:1.7}h1{font-size:18px;margin:0 0 10px}p{font-size:14px;color:#94a3b8;margin:0}</style></head><body><div class=\"box\"><h1>🔒 此即時字幕已啟用存取保護</h1><p>請掃描現場主控台畫面上的 QR Code 加入，或向音控同工索取含存取權杖的網址。</p></div></body></html>";

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BroadcastEvent {
    Snapshot {
        target_label: String,
        captions: Vec<CaptionEntry>,
    },
    Caption {
        entry: CaptionEntry,
    },
    TargetChanged {
        target_label: String,
    },
    Clear,
}

/// 透過作業系統 CSPRNG（`getrandom`）產生 96-bit 不可預測的 URL 安全存取權杖（16 碼 hex）
pub fn generate_access_token() -> String {
    let mut bytes = [0u8; 12];
    if getrandom::getrandom(&mut bytes).is_err() {
        // 極端備援：僅在 OS RNG 異常時使用時間戳＋PID 混湊
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u128;
        let mixed = nanos ^ (pid << 64);
        bytes.copy_from_slice(&mixed.to_le_bytes()[..12]);
    }
    let mut out = String::with_capacity(24);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// 偵測本機 Wi-Fi / 區網 IPv4 位址清單（過濾虛擬與無效位址，標記推薦介面）
pub fn list_lan_interfaces() -> Vec<NetworkInterfaceInfo> {
    let preferred_ip = local_ip_address::local_ip()
        .ok()
        .and_then(|ip| match ip {
            IpAddr::V4(v4) => Some(v4.to_string()),
            IpAddr::V6(_) => None,
        });

    let mut items = Vec::new();
    if let Ok(ifas) = local_ip_address::list_afinet_netifas() {
        for (name, ip) in ifas {
            if let IpAddr::V4(v4) = ip {
                if v4.is_loopback() || v4.is_link_local() || v4.is_unspecified() {
                    continue;
                }
                let ip_str = v4.to_string();
                let recommended = preferred_ip.as_deref() == Some(ip_str.as_str());
                items.push(NetworkInterfaceInfo {
                    name,
                    ip: ip_str,
                    recommended,
                });
            }
        }
    }

    if items.is_empty() {
        items.push(NetworkInterfaceInfo {
            name: "localhost".to_string(),
            ip: "127.0.0.1".to_string(),
            recommended: true,
        });
    }

    // 推薦的 Wi-Fi 區網介面排在最前面
    items.sort_by(|a, b| {
        b.recommended
            .cmp(&a.recommended)
            .then_with(|| is_private_lan(&b.ip).cmp(&is_private_lan(&a.ip)))
            .then_with(|| a.name.cmp(&b.name))
    });
    items
}

fn is_private_lan(ip: &str) -> bool {
    ip.starts_with("192.168.") || ip.starts_with("10.") || ip.starts_with("172.")
}

/// 內嵌於桌面主程式的單埠 Wi-Fi HTTP + WebSocket 觀眾字幕伺服器
pub struct CaptionBroadcastServer {
    port: u16,
    running: Arc<AtomicBool>,
    audience_count: Arc<AtomicUsize>,
    tx: broadcast::Sender<String>,
    _history: Arc<RwLock<VecDeque<CaptionEntry>>>,
    _target_label: Arc<RwLock<String>>,
    _access_token: Arc<RwLock<Option<String>>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl CaptionBroadcastServer {
    pub fn start(
        runtime: &tokio::runtime::Handle,
        port: u16,
        history: Arc<RwLock<VecDeque<CaptionEntry>>>,
        target_label: Arc<RwLock<String>>,
        access_token: Arc<RwLock<Option<String>>>,
    ) -> Result<Self> {
        let (tx, _) = broadcast::channel::<String>(256);
        let running = Arc::new(AtomicBool::new(true));
        let audience_count = Arc::new(AtomicUsize::new(0));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let conn_limiter = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNECTIONS));

        let std_listener = std::net::TcpListener::bind(("0.0.0.0", port))
            .with_context(|| format!("無法監聽區網埠號 0.0.0.0:{port}（可能已被其他程式佔用）"))?;
        std_listener.set_nonblocking(true)?;

        let tx_clone = tx.clone();
        let running_clone = running.clone();
        let audience_clone = audience_count.clone();
        let history_clone = history.clone();
        let label_clone = target_label.clone();
        let token_clone = access_token.clone();

        runtime.spawn(async move {
            let Ok(listener) = TcpListener::from_std(std_listener) else {
                running_clone.store(false, Ordering::Relaxed);
                return;
            };

            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => {
                        break;
                    }
                    accept_res = listener.accept() => {
                        match accept_res {
                            Ok((stream, _addr)) => {
                                let Ok(permit) = conn_limiter.clone().try_acquire_owned() else {
                                    tracing::warn!("Connection cap ({MAX_CONCURRENT_CONNECTIONS}) reached; rejecting incoming client");
                                    drop(stream);
                                    continue;
                                };
                                let tx = tx_clone.clone();
                                let count = audience_clone.clone();
                                let hist = history_clone.clone();
                                let label = label_clone.clone();
                                let token = token_clone.clone();
                                tokio::spawn(async move {
                                    let _permit = permit;
                                    handle_connection(stream, tx, count, hist, label, token).await;
                                });
                            }
                            Err(err) => {
                                tracing::warn!("Server accept error: {err}");
                            }
                        }
                    }
                }
            }

            running_clone.store(false, Ordering::Relaxed);
        });

        Ok(Self {
            port,
            running,
            audience_count,
            tx,
            _history: history,
            _target_label: target_label,
            _access_token: access_token,
            shutdown_tx: Some(shutdown_tx),
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn audience_count(&self) -> usize {
        self.audience_count.load(Ordering::Relaxed)
    }

    pub fn broadcast(&self, event: &BroadcastEvent) {
        if let Ok(json) = serde_json::to_string(event) {
            let _ = self.tx.send(json);
        }
    }

    pub fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.running.store(false, Ordering::Relaxed);
    }
}

impl Drop for CaptionBroadcastServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// 常數時間字串比對（避免計時側通道推斷存取權杖）
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_query_param<'a>(target: &'a str, key: &str) -> Option<&'a str> {
    let (_, query) = target.split_once('?')?;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

fn is_request_authorized(request_target: &str, expected_token: &Option<String>) -> bool {
    let Some(expected) = expected_token.as_deref() else {
        return true;
    };
    let Some(provided) = extract_query_param(request_target, "token") else {
        return false;
    };
    constant_time_eq(provided.as_bytes(), expected.as_bytes())
}

fn has_websocket_upgrade_header(head: &str) -> bool {
    head.lines().skip(1).any(|line| {
        if let Some((name, value)) = line.split_once(':') {
            name.trim().eq_ignore_ascii_case("upgrade")
                && value.trim().eq_ignore_ascii_case("websocket")
        } else {
            false
        }
    })
}

async fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Cache-Control: no-store\r\n\
         {SECURITY_HEADERS}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    let _ = timeout(HTTP_IO_TIMEOUT, stream.write_all(resp.as_bytes())).await;
}

async fn handle_connection(
    mut stream: TcpStream,
    tx: broadcast::Sender<String>,
    audience_count: Arc<AtomicUsize>,
    history: Arc<RwLock<VecDeque<CaptionEntry>>>,
    target_label: Arc<RwLock<String>>,
    access_token: Arc<RwLock<Option<String>>>,
) {
    // 預覽 HTTP 標頭（帶 5 秒逾時，防止慢速連線卡死 task）
    let mut peek_buf = [0u8; 2048];
    let n = match timeout(HTTP_IO_TIMEOUT, stream.peek(&mut peek_buf)).await {
        Ok(Ok(n)) if n > 0 => n,
        _ => return,
    };

    let head = String::from_utf8_lossy(&peek_buf[..n]);
    let first_line = head.lines().next().unwrap_or("");
    let request_target = first_line.split_whitespace().nth(1).unwrap_or("/");
    let path_only = request_target
        .split_once('?')
        .map(|(p, _)| p)
        .unwrap_or(request_target);

    let expected_token = access_token.read().clone();
    let authorized = is_request_authorized(request_target, &expected_token);

    if has_websocket_upgrade_header(&head) {
        if !authorized || path_only != "/ws" {
            let mut drain = vec![0u8; n];
            let _ = timeout(HTTP_IO_TIMEOUT, stream.read(&mut drain)).await;
            write_http_response(&mut stream, "403 Forbidden", "text/plain; charset=utf-8", "Forbidden").await;
            return;
        }
        handle_websocket(stream, tx, audience_count, history, target_label).await;
        return;
    }

    // 一般 HTTP 請求（觀眾掃 QR 開啟字幕頁或輪詢狀態）
    let mut req_buf = vec![0u8; n];
    let _ = timeout(HTTP_IO_TIMEOUT, stream.read(&mut req_buf)).await;

    if !authorized {
        if path_only == "/api/state" {
            write_http_response(
                &mut stream,
                "403 Forbidden",
                "application/json; charset=utf-8",
                r#"{"error":"forbidden"}"#,
            )
            .await;
        } else {
            write_http_response(
                &mut stream,
                "403 Forbidden",
                "text/html; charset=utf-8",
                FORBIDDEN_HTML,
            )
            .await;
        }
        return;
    }

    if path_only == "/api/state" {
        let snap = BroadcastEvent::Snapshot {
            target_label: target_label.read().clone(),
            captions: history.read().iter().cloned().collect(),
        };
        let body = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
        write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", &body).await;
    } else if path_only == "/" || path_only == "/index.html" {
        write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", VIEWER_HTML).await;
    } else {
        write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", "Not Found").await;
    }
}

async fn handle_websocket(
    stream: TcpStream,
    tx: broadcast::Sender<String>,
    audience_count: Arc<AtomicUsize>,
    history: Arc<RwLock<VecDeque<CaptionEntry>>>,
    target_label: Arc<RwLock<String>>,
) {
    let mut ws_cfg = WebSocketConfig::default();
    ws_cfg.max_message_size = Some(WS_MAX_INCOMING_BYTES);
    ws_cfg.max_frame_size = Some(WS_MAX_INCOMING_BYTES);

    let Ok(Ok(ws_stream)) = timeout(
        WS_HANDSHAKE_TIMEOUT,
        tokio_tungstenite::accept_async_with_config(stream, Some(ws_cfg)),
    )
    .await
    else {
        return;
    };

    audience_count.fetch_add(1, Ordering::Relaxed);
    let (mut ws_tx, mut ws_rx) = ws_stream.split();

    // 連線後立即推送目前目標語言與近期字幕紀錄，讓中途掃碼加入的觀眾立刻接軌
    let initial = BroadcastEvent::Snapshot {
        target_label: target_label.read().clone(),
        captions: history.read().iter().cloned().collect(),
    };
    if let Ok(json) = serde_json::to_string(&initial) {
        if timeout(WS_SEND_TIMEOUT, ws_tx.send(Message::Text(json.into())))
            .await
            .is_err()
        {
            audience_count.fetch_sub(1, Ordering::Relaxed);
            return;
        }
    }

    let mut rx = tx.subscribe();

    loop {
        tokio::select! {
            recv = rx.recv() => {
                match recv {
                    Ok(payload) => {
                        match timeout(WS_SEND_TIMEOUT, ws_tx.send(Message::Text(payload.into()))).await {
                            Ok(Ok(())) => {}
                            _ => break,
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = ws_rx.next() => {
                match incoming {
                    Some(Ok(Message::Ping(p))) => {
                        if timeout(WS_SEND_TIMEOUT, ws_tx.send(Message::Pong(p))).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }

    audience_count.fetch_sub(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_unique_24char_hex_access_tokens() {
        let t1 = generate_access_token();
        let t2 = generate_access_token();
        assert_eq!(t1.len(), 24);
        assert_eq!(t2.len(), 24);
        assert_ne!(t1, t2);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn enforces_access_token_validation_and_upgrade_header_parsing() {
        let expected = Some("abcdef0123456789abcdef01".to_string());
        assert!(is_request_authorized("/?token=abcdef0123456789abcdef01", &expected));
        assert!(is_request_authorized("/ws?foo=1&token=abcdef0123456789abcdef01", &expected));
        assert!(!is_request_authorized("/", &expected));
        assert!(!is_request_authorized("/api/state", &expected));
        assert!(!is_request_authorized("/?token=wrong", &expected));
        assert!(is_request_authorized("/", &None));

        assert!(has_websocket_upgrade_header(
            "GET /ws HTTP/1.1\r\nHost: 192.168.1.5:8765\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        ));
        assert!(!has_websocket_upgrade_header(
            "GET /?q=upgrade:websocket HTTP/1.1\r\nHost: 192.168.1.5:8765\r\n"
        ));
    }
}
