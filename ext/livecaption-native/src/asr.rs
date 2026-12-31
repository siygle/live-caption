use crate::hardware::asr_provider_candidates;
use crate::models::{AsrModelFiles, ModelManager};
use crate::types::{AsrProfile, ComputePreference};
use anyhow::{Result, anyhow};
use zhconv::{Variant, zhconv};

/// 內嵌開源語音辨識引擎（sherpa-onnx）：
/// 同時支援 Whisper 架構（Breeze-ASR-26 / Breeze-ASR-25）與阿里 Qwen3-ASR（0.6B / 1.7B，支援講道熱詞注入）
pub struct EmbeddedAsrEngine {
    #[cfg(feature = "ai-engines")]
    recognizer: sherpa_onnx::OfflineRecognizer,
    active_provider: String,
    profile: AsrProfile,
    hotwords: Option<String>,
}

impl EmbeddedAsrEngine {
    pub fn load(
        models: &ModelManager,
        profile: AsrProfile,
        pref: ComputePreference,
        hotwords: Option<String>,
    ) -> Result<Self> {
        let files = models.asr_files(profile);
        if !files.is_complete() {
            return Err(anyhow!(
                "尚未下載 {} 模型檔案，請點選「立即下載」或至「模型管理」一鍵安裝（模型目錄：{}）",
                profile.label(),
                models.root_dir().display()
            ));
        }

        let normalized_hotwords = hotwords
            .map(|h| h.trim().to_string())
            .filter(|h| !h.is_empty());

        #[cfg(feature = "ai-engines")]
        {
            let threads = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 8) as i32)
                .unwrap_or(4);

            let candidates = asr_provider_candidates(pref);
            let mut last_err = String::new();

            for provider in candidates {
                let mut config = sherpa_onnx::OfflineRecognizerConfig::default();
                let mut hotwords_active = false;
                match &files {
                    AsrModelFiles::Whisper {
                        encoder,
                        decoder,
                        tokens,
                    } => {
                        config.model_config.whisper = sherpa_onnx::OfflineWhisperModelConfig {
                            encoder: Some(encoder.to_string_lossy().into_owned()),
                            decoder: Some(decoder.to_string_lossy().into_owned()),
                            language: Some("zh".to_string()),
                            task: Some("transcribe".to_string()),
                            tail_paddings: -1,
                            ..Default::default()
                        };
                        config.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
                    }
                    AsrModelFiles::Qwen3Asr {
                        conv_frontend,
                        encoder,
                        decoder,
                        tokenizer_dir,
                        ..
                    } => {
                        hotwords_active = normalized_hotwords.is_some();
                        config.model_config.qwen3_asr = sherpa_onnx::OfflineQwen3ASRModelConfig {
                            conv_frontend: Some(conv_frontend.to_string_lossy().into_owned()),
                            encoder: Some(encoder.to_string_lossy().into_owned()),
                            decoder: Some(decoder.to_string_lossy().into_owned()),
                            tokenizer: Some(tokenizer_dir.to_string_lossy().into_owned()),
                            max_total_len: if hotwords_active { 768 } else { 512 },
                            max_new_tokens: 128,
                            temperature: 1e-6,
                            top_p: 0.8,
                            seed: 42,
                            hotwords: normalized_hotwords.clone(),
                        };
                    }
                }

                config.model_config.num_threads = threads;
                config.model_config.provider = Some(provider.to_string());
                config.model_config.debug = false;

                match sherpa_onnx::OfflineRecognizer::create(&config) {
                    Some(recognizer) => {
                        let hw_badge = if hotwords_active { " · 熱詞" } else { "" };
                        tracing::info!(
                            "ASR loaded ({}) with provider={provider}, threads={threads}, hotwords={hotwords_active}",
                            profile.label()
                        );
                        return Ok(Self {
                            recognizer,
                            active_provider: format!("{provider} · {}{hw_badge}", profile.pack_id()),
                            profile,
                            hotwords: normalized_hotwords,
                        });
                    }
                    None => {
                        last_err = format!("provider={provider} 初始化失敗，嘗試下一個硬體後端");
                        tracing::warn!("{last_err}");
                    }
                }
            }

            Err(anyhow!(
                "所有 ONNX 執行後端均無法載入 {}（最後狀態：{last_err}）",
                profile.label()
            ))
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            let _ = (pref, asr_provider_candidates(pref), normalized_hotwords);
            Err(anyhow!(
                "目前建置未啟用 `ai-engines` feature，無法載入本地 ASR 模型（請使用預設 features 重新編譯）。"
            ))
        }
    }

    pub fn active_provider(&self) -> &str {
        &self.active_provider
    }

    #[allow(dead_code)]
    pub fn profile(&self) -> AsrProfile {
        self.profile
    }

    pub fn supports_hotwords(&self) -> bool {
        matches!(
            self.profile,
            AsrProfile::Qwen3Asr06b | AsrProfile::Qwen3Asr17b
        )
    }

    pub fn hotwords(&self) -> Option<&str> {
        self.hotwords.as_deref()
    }

    /// 辨識一段 16kHz 單聲道語音，回傳清理後的文字
    pub fn transcribe(&self, samples_16k: &[f32]) -> Result<String> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }

        #[cfg(feature = "ai-engines")]
        {
            let stream = self.recognizer.create_stream();
            stream.accept_waveform(16_000, samples_16k);
            self.recognizer.decode(&stream);
            let text = stream
                .get_result()
                .map(|r| clean_asr_output(&r.text))
                .unwrap_or_default();
            Ok(text)
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            Ok(String::new())
        }
    }
}

/// 清理 Whisper / Breeze / Qwen3-ASR 常見雜訊與標籤
pub fn clean_asr_output(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // 清理部分 Qwen3-ASR 輸出的語言前綴標籤（若有）
    let cleaned = if let Some((_, rest)) = trimmed.split_once("<asr_text>") {
        rest.trim()
    } else {
        trimmed
    };
    if cleaned.is_empty() {
        return String::new();
    }
    // 過濾 Whisper 靜音常見幻覺短詞
    const HALLUCINATIONS: &[&str] = &[
        "字幕由",
        "請不吝點讚",
        "訂閱",
        "感謝觀看",
        "謝謝觀看",
        "Thanks for watching",
    ];
    if cleaned.chars().count() <= 16 && HALLUCINATIONS.iter().any(|h| cleaned.contains(h)) {
        return String::new();
    }
    // 強制將簡體字（如 Qwen3-ASR 預設簡體輸出）即時轉換為台灣繁體中文與台灣常用詞
    to_taiwan_traditional(cleaned)
}

/// 簡體轉台灣繁體中文（zhconv ZhTW + 常見台灣慣用詞微調）
pub fn to_taiwan_traditional(input: &str) -> String {
    let mut out = zhconv(input, Variant::ZhTW);
    for (from, to) in [
        ("視頻", "影片"),
        ("網絡", "網路"),
        ("屏幕", "螢幕"),
        ("信息", "資訊"),
        ("默認", "預設"),
    ] {
        if out.contains(from) {
            out = out.replace(from, to);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_known_silence_hallucinations() {
        assert_eq!(clean_asr_output("  感謝觀看  "), "");
        assert_eq!(clean_asr_output("  今仔日天氣真好  "), "今仔日天氣真好");
        assert_eq!(
            clean_asr_output("language Chinese<asr_text>大家好，今天来测试视频软件和网络字幕"),
            "大家好，今天來測試影片軟體和網路字幕"
        );
    }
}
