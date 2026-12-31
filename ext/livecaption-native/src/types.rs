use serde::{Deserialize, Serialize};

/// 翻譯目標語言（由電腦主控端選擇）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetLanguage {
    /// 翻譯／轉寫為標準台灣華語（繁體中文）
    Mandarin,
    /// 翻譯／轉寫為台灣台語（教育部台語漢字）
    Taigi,
    /// 純辨識模式（原語直出，不經過翻譯模型，延遲最低）
    Passthrough,
}

impl TargetLanguage {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "taigi" | "nan" | "taiwanese" => Self::Taigi,
            "passthrough" | "raw" | "none" => Self::Passthrough,
            _ => Self::Mandarin,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::Mandarin => "mandarin",
            Self::Taigi => "taigi",
            Self::Passthrough => "passthrough",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mandarin => "華語（繁體中文）",
            Self::Taigi => "台語（台文漢字）",
            Self::Passthrough => "純辨識（原語直出）",
        }
    }
}

/// 語音辨識（ASR）模型選擇
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrProfile {
    /// MediaTek Breeze-ASR-26（國台語夾雜／台語首選）
    BreezeAsr26Taigi,
    /// Alibaba Qwen3-ASR-0.6B INT8（輕量快速，支援華語＋閩南語／台語＋多語言）
    Qwen3Asr06b,
    /// Alibaba Qwen3-ASR-1.7B INT8（高精準度，支援華語＋閩南語／台語＋多語言）
    Qwen3Asr17b,
    /// MediaTek Breeze-ASR-25（台灣華語／中英夾雜）
    BreezeAsr25Mandarin,
}

impl AsrProfile {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "qwen3_asr_06b" | "qwen3-asr-0.6b" | "qwen0.6b" => Self::Qwen3Asr06b,
            "qwen3_asr_17b" | "qwen3-asr-1.7b" | "qwen1.7b" => Self::Qwen3Asr17b,
            "breeze25" | "breeze_asr_25" | "mandarin" => Self::BreezeAsr25Mandarin,
            _ => Self::BreezeAsr26Taigi,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::BreezeAsr26Taigi => "breeze26",
            Self::Qwen3Asr06b => "qwen3_asr_06b",
            Self::Qwen3Asr17b => "qwen3_asr_17b",
            Self::BreezeAsr25Mandarin => "breeze25",
        }
    }

    pub fn pack_id(self) -> &'static str {
        match self {
            Self::BreezeAsr26Taigi => "breeze-asr-26",
            Self::Qwen3Asr06b => "qwen3-asr-0.6b",
            Self::Qwen3Asr17b => "qwen3-asr-1.7b",
            Self::BreezeAsr25Mandarin => "breeze-asr-25",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BreezeAsr26Taigi => "Breeze-ASR-26（台語＋華語夾雜）",
            Self::Qwen3Asr06b => "Qwen3-ASR 0.6B（輕量快速·華語/閩南語）",
            Self::Qwen3Asr17b => "Qwen3-ASR 1.7B（高精準·華語/閩南語）",
            Self::BreezeAsr25Mandarin => "Breeze-ASR-25（台灣華語／中英）",
        }
    }
}

/// 內嵌翻譯 LLM 模型選擇（GGUF，零外部依賴）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslatorProfile {
    /// Qwen2.5-3B-Instruct Q4_K_M（~1.9 GB，翻譯品質較高）
    Qwen25_3b,
    /// Qwen2.5-1.5B-Instruct Q4_K_M（~1.0 GB，速度最快、純 CPU 筆電推薦）
    Qwen25_1_5b,
}

impl TranslatorProfile {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "qwen1.5b" | "qwen25-1.5b-gguf" | "1.5b" => Self::Qwen25_1_5b,
            _ => Self::Qwen25_3b,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::Qwen25_3b => "qwen3b",
            Self::Qwen25_1_5b => "qwen1.5b",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen25_3b => "Qwen2.5-3B（推薦）",
            Self::Qwen25_1_5b => "Qwen2.5-1.5B（輕量）",
        }
    }
}

/// 硬體加速設定（預設自動偵測）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputePreference {
    Auto,
    CpuOnly,
}

impl ComputePreference {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "cpu" | "cpu_only" => Self::CpuOnly,
            _ => Self::Auto,
        }
    }
}

/// 系統資源配額模式（控制 AI 執行緒數與作業系統排程優先權，避免影響同台電腦的簡報／OBS／瀏覽器）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceMode {
    /// 背景友善模式（預設）：預留至少 2 顆核心給系統與其他 App，並調降 AI 推論執行緒優先權
    Friendly,
    /// 全速模式：盡可能使用多核心與標準優先權（適合專機字幕電腦）
    MaxPerformance,
}

impl ResourceMode {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "max" | "max_performance" | "performance" | "full" => Self::MaxPerformance,
            _ => Self::Friendly,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::Friendly => "friendly",
            Self::MaxPerformance => "max_performance",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Friendly => "背景友善（留核給 PPT／OBS）",
            Self::MaxPerformance => "全速模式（專機最高效能）",
        }
    }
}

/// 語音端點切句速度模式（控制 VAD 靜音停頓與單句最長秒數）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatencyMode {
    /// 低延遲即時模式：約 0.32 秒停頓切句、單句最長 5 秒（預設，最適合現場講道即時跟上）
    LowLatency,
    /// 長句精準模式：約 0.55 秒停頓切句、單句最長 10 秒（語意最完整但出字稍慢）
    Accurate,
}

impl LatencyMode {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "accurate" | "long" | "high_accuracy" => Self::Accurate,
            _ => Self::LowLatency,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::LowLatency => "low_latency",
            Self::Accurate => "accurate",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LowLatency => "低延遲即時（5秒切句）",
            Self::Accurate => "長句精準（10秒切句）",
        }
    }
}

/// 基督教聚會／講道用語校正模式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChurchProfile {
    /// 一般日常模式（不套用宗教專詞規則）
    General,
    /// 長老教會／台語傳統（上帝、聖神、主日禮拜、祈禱）
    Presbyterian,
    /// 國語／一般教會（神、聖靈、主日崇拜、禱告）
    MandarinChurch,
}

impl ChurchProfile {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "presbyterian" | "pct" | "taigi_church" => Self::Presbyterian,
            "mandarin_church" | "church" | "evangelical" => Self::MandarinChurch,
            _ => Self::General,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Presbyterian => "presbyterian",
            Self::MandarinChurch => "mandarin_church",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::General => "一般日常模式",
            Self::Presbyterian => "長老教會講道（上帝／聖神）",
            Self::MandarinChurch => "國語教會講道（神／聖靈）",
        }
    }

    pub fn is_sermon_mode(self) -> bool {
        !matches!(self, Self::General)
    }
}

/// 講道模式完整設定（宗派用語、本週經文／講題、自訂詞彙）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SermonSettings {
    pub profile: ChurchProfile,
    pub sermon_context: String,
    pub custom_terms: String,
}

impl Default for SermonSettings {
    fn default() -> Self {
        Self {
            profile: ChurchProfile::General,
            sermon_context: String::new(),
            custom_terms: String::new(),
        }
    }
}

/// 單筆即時字幕紀錄
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptionEntry {
    pub id: u64,
    pub timestamp: String,
    pub original: String,
    pub translated: String,
    pub target_language: String,
    pub target_label: String,
    pub latency_ms: u64,
    pub backend_note: String,
    /// `false` 代表第一階段 ASR 即時草稿（翻譯校正中）；`true` 代表已完成最終校正／翻譯
    pub is_final: bool,
}

/// 音訊輸入裝置資訊
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u16,
}

/// 本機網路介面（讓主控端可在多張網卡時切換正確 Wi-Fi IP）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkInterfaceInfo {
    pub name: String,
    pub ip: String,
    pub recommended: bool,
}

/// 硬體偵測報告
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareReport {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub detected_gpus: Vec<String>,
    pub asr_provider: String,
    pub llm_backend: String,
    pub ai_engines_compiled: bool,
}

/// 單個開源模型套件的安裝與下載狀態
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub id: String,
    pub name: String,
    pub category: String,
    pub description: String,
    pub installed: bool,
    pub size_hint: String,
    pub download_progress: f32,
    pub downloading: bool,
    pub missing_files: Vec<String>,
}

/// QR Code 矩陣資料（提供給 Native Shell `<Canvas>` 繪製）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QrMatrixPayload {
    pub text: String,
    pub size: usize,
    /// `size * size` 個 0/1，行優先排列
    pub modules: Vec<u8>,
}

/// 推送給 TSX 主控端的整體狀態快照
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSnapshot {
    pub running: bool,
    pub status_text: String,
    pub last_error: Option<String>,
    pub target_language: String,
    pub target_label: String,
    pub asr_profile: String,
    pub asr_label: String,
    pub translator_profile: String,
    pub translator_label: String,
    pub asr_ready: bool,
    pub translator_ready: bool,
    pub system_audio_supported: bool,
    pub selected_device: Option<String>,
    pub audio_level: f32,
    pub speech_detected: bool,
    pub server_running: bool,
    pub server_port: u16,
    pub selected_ip: String,
    pub join_url: String,
    pub token_required: bool,
    pub audience_count: usize,
    pub active_asr_provider: String,
    pub active_llm_backend: String,
    pub latency_mode: String,
    pub latency_label: String,
    pub resource_mode: String,
    pub resource_label: String,
    pub church_profile: String,
    pub church_label: String,
    pub sermon_context: String,
    pub custom_terms: String,
    pub models_dir: String,
    pub captions_version: u64,
    pub captions_unchanged: bool,
    pub captions: Vec<CaptionEntry>,
    pub total_captions: u64,
}
