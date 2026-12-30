use crate::types::{CaptionEntry, NetworkInterfaceInfo};
use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use parking_lot::RwLock;
use serde::Serialize;
use std::collections::VecDeque;
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, oneshot};
use tokio_tungstenite::tungstenite::Message;

const VIEWER_HTML: &str = include_str!("../assets/viewer.html");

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
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl CaptionBroadcastServer {
    pub fn start(
        runtime: &tokio::runtime::Handle,
        port: u16,
        history: Arc<RwLock<VecDeque<CaptionEntry>>>,
        target_label: Arc<RwLock<String>>,
    ) -> Result<Self> {
        let (tx, _) = broadcast::channel::<String>(256);
        let running = Arc::new(AtomicBool::new(true));
        let audience_count = Arc::new(AtomicUsize::new(0));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let std_listener = std::net::TcpListener::bind(("0.0.0.0", port))
            .with_context(|| format!("無法監聽區網埠號 0.0.0.0:{port}（可能已被其他程式佔用）"))?;
        std_listener.set_nonblocking(true)?;

        let tx_clone = tx.clone();
        let running_clone = running.clone();
        let audience_clone = audience_count.clone();
        let history_clone = history.clone();
        let label_clone = target_label.clone();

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
                                let tx = tx_clone.clone();
                                let count = audience_clone.clone();
                                let hist = history_clone.clone();
                                let label = label_clone.clone();
                                tokio::spawn(async move {
                                    handle_connection(stream, tx, count, hist, label).await;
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

async fn handle_connection(
    mut stream: TcpStream,
    tx: broadcast::Sender<String>,
    audience_count: Arc<AtomicUsize>,
    history: Arc<RwLock<VecDeque<CaptionEntry>>>,
    target_label: Arc<RwLock<String>>,
) {
    // 使用 peek 預覽 HTTP 標頭：若是 WebSocket Upgrade，保留完整封包交給 tokio-tungstenite 握手
    let mut peek_buf = [0u8; 2048];
    let n = match stream.peek(&mut peek_buf).await {
        Ok(n) if n > 0 => n,
        _ => return,
    };

    let head = String::from_utf8_lossy(&peek_buf[..n]);
    let head_lower = head.to_ascii_lowercase();

    if head_lower.contains("upgrade: websocket") {
        handle_websocket(stream, tx, audience_count, history, target_label).await;
        return;
    }

    // 一般 HTTP 請求（觀眾掃 QR 開啟字幕頁或輪詢狀態）
    let mut req_buf = vec![0u8; n];
    let _ = stream.read(&mut req_buf).await;
    let first_line = head.lines().next().unwrap_or("");
    let path = first_line.split_whitespace().nth(1).unwrap_or("/");

    if path.starts_with("/api/state") {
        let snap = BroadcastEvent::Snapshot {
            target_label: target_label.read().clone(),
            captions: history.read().iter().cloned().collect(),
        };
        let body = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes()).await;
    } else if path == "/" || path.starts_with("/?") || path == "/index.html" {
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            VIEWER_HTML.len(),
            VIEWER_HTML
        );
        let _ = stream.write_all(resp.as_bytes()).await;
    } else {
        let body = "Not Found";
        let resp = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes()).await;
    }
}

async fn handle_websocket(
    stream: TcpStream,
    tx: broadcast::Sender<String>,
    audience_count: Arc<AtomicUsize>,
    history: Arc<RwLock<VecDeque<CaptionEntry>>>,
    target_label: Arc<RwLock<String>>,
) {
    let Ok(ws_stream) = tokio_tungstenite::accept_async(stream).await else {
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
        let _ = ws_tx.send(Message::Text(json.into())).await;
    }

    let mut rx = tx.subscribe();

    loop {
        tokio::select! {
            recv = rx.recv() => {
                match recv {
                    Ok(payload) => {
                        if ws_tx.send(Message::Text(payload.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = ws_rx.next() => {
                match incoming {
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws_tx.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }

    audience_count.fetch_sub(1, Ordering::Relaxed);
}
