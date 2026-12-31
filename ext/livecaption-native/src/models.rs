use crate::types::{AsrProfile, ModelStatus, TranslatorProfile};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use parking_lot::RwLock;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone)]
pub struct ModelFileSpec {
    pub relative_path: &'static str,
    pub url: &'static str,
}

#[derive(Debug, Clone)]
pub struct ModelPackSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub size_hint: &'static str,
    pub files: &'static [ModelFileSpec],
}

pub const SILERO_VAD_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "vad/silero_vad.onnx",
    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
}];

pub const BREEZE_ASR_26_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "breeze-asr-26/breeze-asr-26-large-v2-encoder.int8.onnx",
        url: "https://huggingface.co/weemed/Breeze-ASR-26-ONNX/resolve/main/breeze-asr-26-large-v2-encoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "breeze-asr-26/breeze-asr-26-large-v2-decoder.int8.onnx",
        url: "https://huggingface.co/weemed/Breeze-ASR-26-ONNX/resolve/main/breeze-asr-26-large-v2-decoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "breeze-asr-26/breeze-asr-26-large-v2-tokens.txt",
        url: "https://huggingface.co/weemed/Breeze-ASR-26-ONNX/resolve/main/breeze-asr-26-large-v2-tokens.txt",
    },
];

pub const BREEZE_ASR_25_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "breeze-asr-25/breeze-asr-25-half-encoder.int8.onnx",
        url: "https://huggingface.co/MediaTek-Research/Breeze-ASR-25-onnx-250806/resolve/main/breeze-asr-25-half-encoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "breeze-asr-25/breeze-asr-25-half-decoder.int8.onnx",
        url: "https://huggingface.co/MediaTek-Research/Breeze-ASR-25-onnx-250806/resolve/main/breeze-asr-25-half-decoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "breeze-asr-25/breeze-asr-25-half-tokens.txt",
        url: "https://huggingface.co/MediaTek-Research/Breeze-ASR-25-onnx-250806/resolve/main/breeze-asr-25-half-tokens.txt",
    },
];

pub const QWEN3_ASR_06B_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/conv_frontend.onnx",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/conv_frontend.onnx",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/encoder.int8.onnx",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/encoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/decoder.int8.onnx",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/decoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/tokenizer/config.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/tokenizer/config.json",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/tokenizer/generation_config.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/tokenizer/generation_config.json",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/tokenizer/merges.txt",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/tokenizer/merges.txt",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/tokenizer/tokenizer_config.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/tokenizer/tokenizer_config.json",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-0.6b/tokenizer/vocab.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-0.6B-int8/resolve/main/tokenizer/vocab.json",
    },
];

pub const QWEN3_ASR_17B_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/conv_frontend.onnx",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/conv_frontend.onnx",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/encoder.int8.onnx",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/encoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/decoder.int8.onnx",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/decoder.int8.onnx",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/decoder.int8.onnx.data",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/decoder.int8.onnx.data",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/tokenizer/config.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/tokenizer/config.json",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/tokenizer/generation_config.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/tokenizer/generation_config.json",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/tokenizer/merges.txt",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/tokenizer/merges.txt",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/tokenizer/tokenizer_config.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/tokenizer/tokenizer_config.json",
    },
    ModelFileSpec {
        relative_path: "qwen3-asr-1.7b/tokenizer/vocab.json",
        url: "https://huggingface.co/chinayin/sherpa-onnx-qwen3-asr-1.7B-int8/resolve/main/tokenizer/vocab.json",
    },
];

pub const QWEN_3B_GGUF_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "llm/qwen2.5-3b-instruct-q4_k_m.gguf",
    url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
}];

pub const QWEN_1_5B_GGUF_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
}];

pub const MODEL_CATALOG: &[ModelPackSpec] = &[
    ModelPackSpec {
        id: "silero-vad",
        name: "Silero VAD（語音端點偵測）",
        category: "vad",
        description: "自動偵測人聲斷句並過濾靜音雜訊，大幅降低即時字幕延遲與幻覺。",
        size_hint: "~2 MB",
        files: SILERO_VAD_FILES,
    },
    ModelPackSpec {
        id: "breeze-asr-26",
        name: "聯發科 Breeze-ASR-26（台語＋華語夾雜）",
        category: "asr",
        description: "專為台灣台語與國台語夾雜微調的 INT8 ONNX 模型（Apache 2.0 開源）。",
        size_hint: "~1.7 GB",
        files: BREEZE_ASR_26_FILES,
    },
    ModelPackSpec {
        id: "qwen3-asr-0.6b",
        name: "Qwen3-ASR 0.6B（輕量快速·華語/閩南語）",
        category: "asr",
        description: "阿里開源 Qwen3 語音辨識模型 INT8 版，支援華語、閩南語（台語）與多語言，速度極快。",
        size_hint: "~980 MB",
        files: QWEN3_ASR_06B_FILES,
    },
    ModelPackSpec {
        id: "qwen3-asr-1.7b",
        name: "Qwen3-ASR 1.7B（高精準·華語/閩南語）",
        category: "asr",
        description: "阿里開源 Qwen3 語音辨識高精準 INT8 版，適合複雜口音與多語言夾雜。",
        size_hint: "~2.4 GB",
        files: QWEN3_ASR_17B_FILES,
    },
    ModelPackSpec {
        id: "breeze-asr-25",
        name: "聯發科 Breeze-ASR-25（台灣華語／中英）",
        category: "asr",
        description: "針對台灣華語與中英混用演講優化的 INT8 ONNX 模型（選配）。",
        size_hint: "~1.7 GB",
        files: BREEZE_ASR_25_FILES,
    },
    ModelPackSpec {
        id: "qwen25-3b-gguf",
        name: "Qwen2.5-3B-Instruct（內嵌即時翻譯模型，推薦）",
        category: "translator",
        description: "透過內嵌 llama.cpp 直接執行台語 ⇄ 華語即時轉譯，無須外部 Ollama。",
        size_hint: "~1.9 GB",
        files: QWEN_3B_GGUF_FILES,
    },
    ModelPackSpec {
        id: "qwen25-1.5b-gguf",
        name: "Qwen2.5-1.5B-Instruct（輕量 CPU 翻譯模型）",
        category: "translator",
        description: "純 CPU 筆電專用輕量化 GGUF 翻譯模型，低記憶體占用。",
        size_hint: "~1.0 GB",
        files: QWEN_1_5B_GGUF_FILES,
    },
];

/// 不同架構 ASR 模型所需的本地路徑組合
#[derive(Debug, Clone)]
pub enum AsrModelFiles {
    Whisper {
        encoder: PathBuf,
        decoder: PathBuf,
        tokens: PathBuf,
    },
    Qwen3Asr {
        conv_frontend: PathBuf,
        encoder: PathBuf,
        decoder: PathBuf,
        tokenizer_dir: PathBuf,
        extra_required: Vec<PathBuf>,
    },
}

impl AsrModelFiles {
    pub fn is_complete(&self) -> bool {
        match self {
            Self::Whisper {
                encoder,
                decoder,
                tokens,
            } => encoder.is_file() && decoder.is_file() && tokens.is_file(),
            Self::Qwen3Asr {
                conv_frontend,
                encoder,
                decoder,
                tokenizer_dir,
                extra_required,
            } => {
                conv_frontend.is_file()
                    && encoder.is_file()
                    && decoder.is_file()
                    && tokenizer_dir.join("vocab.json").is_file()
                    && tokenizer_dir.join("merges.txt").is_file()
                    && extra_required.iter().all(|p| p.is_file())
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct DownloadState {
    downloading: bool,
    progress: f32,
}

#[derive(Clone)]
pub struct ModelManager {
    root_dir: PathBuf,
    progress: Arc<RwLock<HashMap<String, DownloadState>>>,
}

impl ModelManager {
    pub fn new() -> Self {
        let root_dir = resolve_models_dir();
        let _ = std::fs::create_dir_all(&root_dir);
        Self {
            root_dir,
            progress: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn silero_vad_path(&self) -> PathBuf {
        self.root_dir.join("vad/silero_vad.onnx")
    }

    pub fn asr_files(&self, profile: AsrProfile) -> AsrModelFiles {
        match profile {
            AsrProfile::BreezeAsr26Taigi => AsrModelFiles::Whisper {
                encoder: self
                    .root_dir
                    .join("breeze-asr-26/breeze-asr-26-large-v2-encoder.int8.onnx"),
                decoder: self
                    .root_dir
                    .join("breeze-asr-26/breeze-asr-26-large-v2-decoder.int8.onnx"),
                tokens: self
                    .root_dir
                    .join("breeze-asr-26/breeze-asr-26-large-v2-tokens.txt"),
            },
            AsrProfile::BreezeAsr25Mandarin => AsrModelFiles::Whisper {
                encoder: self
                    .root_dir
                    .join("breeze-asr-25/breeze-asr-25-half-encoder.int8.onnx"),
                decoder: self
                    .root_dir
                    .join("breeze-asr-25/breeze-asr-25-half-decoder.int8.onnx"),
                tokens: self
                    .root_dir
                    .join("breeze-asr-25/breeze-asr-25-half-tokens.txt"),
            },
            AsrProfile::Qwen3Asr06b => AsrModelFiles::Qwen3Asr {
                conv_frontend: self.root_dir.join("qwen3-asr-0.6b/conv_frontend.onnx"),
                encoder: self.root_dir.join("qwen3-asr-0.6b/encoder.int8.onnx"),
                decoder: self.root_dir.join("qwen3-asr-0.6b/decoder.int8.onnx"),
                tokenizer_dir: self.root_dir.join("qwen3-asr-0.6b/tokenizer"),
                extra_required: vec![],
            },
            AsrProfile::Qwen3Asr17b => AsrModelFiles::Qwen3Asr {
                conv_frontend: self.root_dir.join("qwen3-asr-1.7b/conv_frontend.onnx"),
                encoder: self.root_dir.join("qwen3-asr-1.7b/encoder.int8.onnx"),
                decoder: self.root_dir.join("qwen3-asr-1.7b/decoder.int8.onnx"),
                tokenizer_dir: self.root_dir.join("qwen3-asr-1.7b/tokenizer"),
                extra_required: vec![self.root_dir.join("qwen3-asr-1.7b/decoder.int8.onnx.data")],
            },
        }
    }

    pub fn is_asr_installed(&self, profile: AsrProfile) -> bool {
        self.asr_files(profile).is_complete()
    }

    /// 啟動時自動挑選已安裝的 ASR 模型（順序：Breeze-ASR-26 -> Qwen3-ASR 0.6B -> Qwen3-ASR 1.7B -> Breeze-ASR-25）
    pub fn default_asr_profile(&self) -> AsrProfile {
        for candidate in [
            AsrProfile::BreezeAsr26Taigi,
            AsrProfile::Qwen3Asr06b,
            AsrProfile::Qwen3Asr17b,
            AsrProfile::BreezeAsr25Mandarin,
        ] {
            if self.is_asr_installed(candidate) {
                return candidate;
            }
        }
        AsrProfile::BreezeAsr26Taigi
    }

    pub fn translator_path(&self, profile: TranslatorProfile) -> PathBuf {
        match profile {
            TranslatorProfile::Qwen25_3b => {
                self.root_dir.join("llm/qwen2.5-3b-instruct-q4_k_m.gguf")
            }
            TranslatorProfile::Qwen25_1_5b => {
                self.root_dir.join("llm/qwen2.5-1.5b-instruct-q4_k_m.gguf")
            }
        }
    }

    /// 偵測預設可用的翻譯模型（若僅安裝 1.5B 則自動選 1.5B，否則優先 3B）
    pub fn default_translator_profile(&self) -> TranslatorProfile {
        if self.translator_path(TranslatorProfile::Qwen25_3b).is_file() {
            TranslatorProfile::Qwen25_3b
        } else if self
            .translator_path(TranslatorProfile::Qwen25_1_5b)
            .is_file()
        {
            TranslatorProfile::Qwen25_1_5b
        } else {
            TranslatorProfile::Qwen25_3b
        }
    }

    /// 依使用者選擇尋找翻譯 GGUF（若指定版本未安裝，自動回退至另一套已安裝的 GGUF）
    pub fn find_translator_gguf(&self, preferred: TranslatorProfile) -> Option<PathBuf> {
        let primary = self.translator_path(preferred);
        if primary.is_file() {
            return Some(primary);
        }
        let fallback = match preferred {
            TranslatorProfile::Qwen25_3b => self.translator_path(TranslatorProfile::Qwen25_1_5b),
            TranslatorProfile::Qwen25_1_5b => self.translator_path(TranslatorProfile::Qwen25_3b),
        };
        if fallback.is_file() {
            return Some(fallback);
        }
        let llm_dir = self.root_dir.join("llm");
        if let Ok(entries) = std::fs::read_dir(llm_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    return Some(p);
                }
            }
        }
        None
    }

    pub fn list_statuses(&self) -> Vec<ModelStatus> {
        let prog_map = self.progress.read();
        MODEL_CATALOG
            .iter()
            .map(|spec| {
                let mut missing = Vec::new();
                for f in spec.files {
                    let full = self.root_dir.join(f.relative_path);
                    if !full.is_file() {
                        missing.push(f.relative_path.to_string());
                    }
                }
                let installed = missing.is_empty();
                let st = prog_map.get(spec.id).cloned().unwrap_or_default();
                ModelStatus {
                    id: spec.id.to_string(),
                    name: spec.name.to_string(),
                    category: spec.category.to_string(),
                    description: spec.description.to_string(),
                    installed,
                    size_hint: spec.size_hint.to_string(),
                    download_progress: if installed { 1.0 } else { st.progress },
                    downloading: st.downloading,
                    missing_files: missing,
                }
            })
            .collect()
    }

    pub async fn download_pack(&self, pack_id: &str) -> Result<()> {
        let spec = MODEL_CATALOG
            .iter()
            .find(|p| p.id == pack_id)
            .with_context(|| format!("找不到模型項目: {pack_id}"))?;

        {
            let mut map = self.progress.write();
            if map.get(pack_id).is_some_and(|s| s.downloading) {
                return Ok(());
            }
            map.insert(
                pack_id.to_string(),
                DownloadState {
                    downloading: true,
                    progress: 0.0,
                },
            );
        }

        let result = self.download_pack_inner(spec).await;

        {
            let mut map = self.progress.write();
            map.insert(
                pack_id.to_string(),
                DownloadState {
                    downloading: false,
                    progress: if result.is_ok() { 1.0 } else { 0.0 },
                },
            );
        }

        result
    }

    async fn download_pack_inner(&self, spec: &ModelPackSpec) -> Result<()> {
        let client = reqwest::Client::builder()
            .user_agent("LiveCaption/1.0 (NativeShell)")
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(60))
            .build()?;

        let total_files = spec.files.len().max(1) as f32;

        for (idx, file_spec) in spec.files.iter().enumerate() {
            let dest = self.root_dir.join(file_spec.relative_path);
            if dest.is_file() {
                continue;
            }
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }

            let part = dest.with_extension("part");
            let resp = client
                .get(file_spec.url)
                .send()
                .await
                .with_context(|| format!("連線下載失敗: {}", file_spec.url))?
                .error_for_status()
                .with_context(|| format!("伺服器回傳錯誤狀態: {}", file_spec.url))?;

            let total_bytes = resp.content_length().unwrap_or(0);
            let mut stream = resp.bytes_stream();
            let mut out = tokio::fs::File::create(&part).await?;
            let mut hasher = Sha256::new();
            let mut downloaded: u64 = 0;

            let write_result: Result<()> = async {
                while let Some(chunk) = stream.next().await {
                    let bytes = chunk?;
                    out.write_all(&bytes).await?;
                    hasher.update(&bytes);
                    downloaded += bytes.len() as u64;

                    let file_ratio = if total_bytes > 0 {
                        (downloaded as f32 / total_bytes as f32).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let overall = ((idx as f32) + file_ratio) / total_files;
                    self.progress.write().insert(
                        spec.id.to_string(),
                        DownloadState {
                            downloading: true,
                            progress: overall.clamp(0.0, 0.99),
                        },
                    );
                }
                out.flush().await?;
                Ok(())
            }
            .await;

            drop(out);

            if let Err(err) = write_result {
                let _ = tokio::fs::remove_file(&part).await;
                return Err(err);
            }

            // 完整性檢查：拒絕空檔或與 Content-Length 不符的截斷檔案
            if downloaded == 0 || (total_bytes > 0 && downloaded != total_bytes) {
                let _ = tokio::fs::remove_file(&part).await;
                anyhow::bail!(
                    "模型檔案下載不完整（{}：預期 {} bytes，實收 {} bytes），已自動清除殘檔。",
                    file_spec.relative_path,
                    total_bytes,
                    downloaded
                );
            }

            let digest = hasher.finalize();
            let sha256_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            tracing::info!(
                "Verified download {} ({downloaded} bytes, sha256={sha256_hex})",
                file_spec.relative_path
            );

            tokio::fs::rename(&part, &dest).await?;
        }

        Ok(())
    }
}

fn resolve_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("LIVECAPTION_MODELS_DIR") {
        let p = PathBuf::from(custom);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local_app_data)
                .join("LiveCaption")
                .join("models");
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("LiveCaption")
                .join("models");
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME") {
            if !xdg_data.trim().is_empty() {
                return PathBuf::from(xdg_data)
                    .join("LiveCaption")
                    .join("models");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("LiveCaption")
                .join("models");
        }
    }

    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("models")
}
