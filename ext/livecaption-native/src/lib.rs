//! Native Shell (`nsh`) Rust 原生模組（`livecaption-native`）：
//! 負責外部音源擷取（WASAPI / CoreAudio）、國台語開源 ASR（sherpa-onnx + Breeze-ASR-26/25）、
//! 零外部依賴內嵌即時翻譯（llama-cpp-2）、QR Code 產生與區網 Wi-Fi 觀眾字幕廣播伺服器。

mod asr;
mod audio;
mod church;
mod hardware;
mod models;
mod pipeline;
mod qr;
mod server;
mod translator;
mod types;
mod vad;

use nsh_core::prelude::*;
use pipeline::LivePipeline;

/// 匯出給 `App.tsx` 的 Native Shell 模組清單
#[native_module("livecaption-native")]
fn native(registry: &mut Registry) {
    registry.class::<LiveCaptionEngine>();
}

/// 供 TSX 介面操控的主控引擎（持有音訊擷取、開源 AI 推論與區網字幕廣播伺服器）
#[class]
pub struct LiveCaptionEngine {
    pipeline: LivePipeline,
}

#[class]
impl LiveCaptionEngine {
    /// 建立並初始化即時字幕引擎（會自動偵測硬體環境並啟動區網 Wi-Fi 字幕伺服器）
    pub fn new() -> Self {
        Self {
            pipeline: LivePipeline::new(),
        }
    }

    /// 取得目前整體狀態快照（JSON 字串，包含收音狀態、音量、觀眾人數與字幕列表）
    pub fn get_snapshot_json(&self) -> String {
        serde_json::to_string(&self.pipeline.snapshot()).unwrap_or_else(|_| "{}".to_string())
    }

    /// 增量狀態快照：若 `last_captions_version` 與目前字幕版本相同，省略歷史字幕陣列以大幅節省輪詢 CPU 開銷
    pub fn get_snapshot_since_json(&self, last_captions_version: u32) -> String {
        serde_json::to_string(&self.pipeline.snapshot_since(Some(last_captions_version as u64)))
            .unwrap_or_else(|_| "{}".to_string())
    }

    /// 取得系統硬體環境與自動偵測到的 GPU/CPU 加速後端報告（JSON）
    pub fn get_hardware_report_json(&self) -> String {
        serde_json::to_string(&self.pipeline.hardware_report())
            .unwrap_or_else(|_| "{}".to_string())
    }

    /// 列出所有可用的外部／內建音訊輸入裝置（JSON 陣列）
    pub fn list_audio_devices_json(&self) -> String {
        serde_json::to_string(&self.pipeline.list_devices()).unwrap_or_else(|_| "[]".to_string())
    }

    /// 列出本機可用的 Wi-Fi / 區網 IPv4 介面（JSON 陣列）
    pub fn list_network_interfaces_json(&self) -> String {
        serde_json::to_string(&self.pipeline.list_interfaces())
            .unwrap_or_else(|_| "[]".to_string())
    }

    /// 取得開源模型安裝與下載進度清單（JSON 陣列）
    pub fn list_models_json(&self) -> String {
        serde_json::to_string(&self.pipeline.list_models()).unwrap_or_else(|_| "[]".to_string())
    }

    /// 取得目前觀眾加入網址的 QR Code 矩陣（JSON：`{ text, size, modules }`）
    pub fn get_qr_matrix_json(&self) -> String {
        match self.pipeline.qr_matrix() {
            Ok(payload) => serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string()),
            Err(_) => "{}".to_string(),
        }
    }

    /// 選擇外部音訊輸入裝置（依裝置名稱）
    pub fn select_audio_device(&self, device_name: String) {
        self.pipeline.set_device(device_name);
    }

    /// 切換對外廣播的區網 IP（當電腦同時有多張網卡／Wi-Fi 時使用）
    pub fn select_lan_ip(&self, ip: String) {
        self.pipeline.set_lan_ip(ip);
    }

    /// 切換目標翻譯語言：`"mandarin"`（華語）、`"taigi"`（台語台文）、`"passthrough"`（純辨識）
    pub fn set_target_language(&self, code: String) {
        self.pipeline.set_target_language(&code);
    }

    /// 切換語音辨識模型：`"breeze26"`（台語＋華語夾雜）或 `"breeze25"`（台灣華語／中英）
    pub fn set_asr_profile(&self, code: String) {
        self.pipeline.set_asr_profile(&code);
    }

    /// 切換內嵌翻譯模型：`"qwen3b"`（Qwen2.5-3B）或 `"qwen1.5b"`（Qwen2.5-1.5B 輕量版）
    pub fn set_translator_profile(&self, code: String) {
        self.pipeline.set_translator_profile(&code);
    }

    /// 切換運算後端策略：`"auto"`（自動偵測 GPU/CPU）或 `"cpu"`（強制純 CPU）
    pub fn set_compute_preference(&self, code: String) {
        self.pipeline.set_compute_preference(&code);
    }

    /// 切換語音切句延遲模式：`"low_latency"`（5秒低延遲，預設）或 `"accurate"`（10秒長句精準）
    pub fn set_latency_mode(&self, code: String) {
        self.pipeline.set_latency_mode(&code);
    }

    /// 切換系統資源配額：`"friendly"`（背景友善，預留核心與降優先權，預設）或 `"max_performance"`（全速模式）
    pub fn set_resource_mode(&self, code: String) {
        self.pipeline.set_resource_mode(&code);
    }

    /// 切換基督教講道用語校正模式：`"general"`（一般）、`"presbyterian"`（長老教會）、`"mandarin_church"`（國語教會）
    pub fn set_church_profile(&self, code: String) {
        self.pipeline.set_church_profile(&code);
    }

    /// 設定本日講道主題／經文背景（即時注入 Qwen3-ASR 熱詞與翻譯校正提示詞）
    pub fn set_sermon_context(&self, text: String) {
        self.pipeline.set_sermon_context(text);
    }

    /// 設定自訂專有名詞表（逗號／頓號／換行分隔，如牧師姓名、教會名稱、聖經地名）
    pub fn set_custom_terms(&self, text: String) {
        self.pipeline.set_custom_terms(text);
    }

    /// 切換區網字幕 QR Code 隨機存取權杖保護（預設開啟，防止未掃碼裝置偷看字幕）
    pub fn set_token_required(&self, enabled: bool) {
        self.pipeline.set_token_required(enabled);
    }

    /// 立即重新產生新的隨機存取權杖並更新 QR Code 網址
    pub fn rotate_access_token(&self) {
        self.pipeline.rotate_access_token();
    }

    /// 重新設定並重啟區網字幕伺服器埠號
    pub fn restart_server(&self, port: u32) -> String {
        match self.pipeline.restart_server(port as u16) {
            Ok(()) => String::new(),
            Err(err) => err.to_string(),
        }
    }

    /// 開始在背景下載指定的開源模型（例如 `"silero-vad"`、`"breeze-asr-26"`、`"qwen25-3b-gguf"`）
    pub fn download_model(&self, pack_id: String) {
        self.pipeline.download_model(pack_id);
    }

    /// 開始即時收音、辨識與翻譯廣播（成功回傳空字串，失敗回傳錯誤訊息）
    pub fn start_session(&self) -> String {
        match self.pipeline.start() {
            Ok(()) => String::new(),
            Err(err) => err.to_string(),
        }
    }

    /// 停止即時收音與推論
    pub fn stop_session(&self) {
        self.pipeline.stop();
    }

    /// 清空主控端與所有觀眾手機上的字幕紀錄
    pub fn clear_captions(&self) {
        self.pipeline.clear_captions();
    }

    /// 發送一筆測試字幕（可於下載模型前先驗證手機掃描 QR Code 的即時同步畫面）
    pub fn send_test_caption(&self, original: String, translated: String) {
        self.pipeline.push_test_caption(&original, &translated);
    }

    /// 匯入本機影片／音訊檔案送入即時辨識與翻譯管線進行實際測試（成功回傳空字串，失敗回傳錯誤訊息）
    pub fn analyze_media_file(&self, file_path: String) -> String {
        match self.pipeline.analyze_media_file(file_path) {
            Ok(()) => String::new(),
            Err(err) => err.to_string(),
        }
    }
}
