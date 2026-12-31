use crate::hardware::asr_provider_candidates;
use crate::models::{AsrModelFiles, ModelManager};
use crate::types::{AsrProfile, ComputePreference};
use anyhow::{Result, anyhow};
use zhconv::{Variant, zhconv};

/// 內嵌開源語音辨識引擎（sherpa-onnx）：
/// 同時支援 Whisper 架構（Breeze-ASR-26 / Breeze-ASR-25）與阿里 Qwen3-ASR（0.6B / 1.7B，支援精簡講道熱詞注入）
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
                            max_total_len: 1024,
                            max_new_tokens: 256,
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

    /// 辨識一段 16kHz 單聲道語音，回傳清理、防熱詞外洩與防重複迴圈後的繁體文字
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
                .map(|r| clean_asr_output_with_hotwords(&r.text, self.hotwords.as_deref()))
                .unwrap_or_default();
            Ok(text)
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            Ok(String::new())
        }
    }
}

/// 清理 Whisper / Breeze / Qwen3-ASR 常見雜訊、重複迴圈與熱詞外洩
#[allow(dead_code)]
pub fn clean_asr_output(raw: &str) -> String {
    clean_asr_output_with_hotwords(raw, None)
}

pub fn clean_asr_output_with_hotwords(raw: &str, active_hotwords: Option<&str>) -> String {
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

    // 強制將簡體字即時轉換為台灣繁體中文與台灣常用詞
    let trad = to_taiwan_traditional(cleaned);

    // 防護 1：過濾 Qwen3-ASR 熱詞清單外洩（例如整串「創世記、出埃及記、利未記…」被當字幕吐出）
    if is_hotword_leak(&trad, active_hotwords) {
        tracing::warn!("Filtered Qwen3-ASR hotword-list leak: {trad}");
        return String::new();
    }

    // 防護 2：截斷／收斂 Breeze-ASR / Whisper 重複迴圈幻覺
    collapse_repetitions(&trad)
}

/// 偵測 Qwen3-ASR 是否把熱詞清單本身當成辨識文字輸出
pub fn is_hotword_leak(text: &str, active_hotwords: Option<&str>) -> bool {
    let Some(hw_str) = active_hotwords else {
        return false;
    };
    let terms: Vec<&str> = hw_str
        .split(',')
        .map(str::trim)
        .filter(|t| t.chars().count() >= 2)
        .collect();
    if terms.len() < 3 {
        return false;
    }

    let mut matched_terms = 0usize;
    let mut matched_chars = 0usize;
    for term in &terms {
        if text.contains(term) {
            matched_terms += 1;
            matched_chars += term.chars().count();
        }
    }

    if matched_terms < 3 {
        return false;
    }

    // 扣除標點與空白後，若超過一半字元都是清單熱詞（或單句內一次出現 >= 5 個清單熱詞且含大量頓號/逗號），判定為熱詞外洩
    let content_chars = text
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, ',' | '，' | '、' | '。' | ';' | '；'))
        .count()
        .max(1);

    let list_separators = text
        .chars()
        .filter(|c| matches!(c, ',' | '，' | '、'))
        .count();

    let coverage = matched_chars as f32 / content_chars as f32;
    coverage >= 0.55 || (matched_terms >= 4 && list_separators >= 3 && coverage >= 0.35)
}

/// 偵測並收斂 ASR／LLM 常見的連續重複詞句迴圈（例如 Breeze-ASR 同一段連續鬼打牆重複 10 次）
pub fn collapse_repetitions(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    if chars.len() < 6 {
        return input.to_string();
    }

    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        // 1) 檢查單字連續鬼打牆（>= 5 次，如「啊啊啊啊啊」）
        let mut same_run = 1usize;
        while i + same_run < chars.len() && chars[i + same_run] == chars[i] {
            same_run += 1;
        }
        if same_run >= 5 {
            out.push(chars[i]);
            i += same_run;
            continue;
        }

        // 2) 檢查 2..=32 字元子句連續重複 >= 3 次（允許中間夾雜空白或標點）
        let max_unit = ((chars.len() - i) / 3).min(32);
        let mut collapsed = false;
        for unit_len in 2..=max_unit {
            let pattern = &chars[i..i + unit_len];
            // 跳過全標點/空白的 pattern
            if pattern
                .iter()
                .all(|c| c.is_whitespace() || matches!(c, ',' | '，' | '。' | '、' | '！' | '？'))
            {
                continue;
            }
            let mut reps = 1usize;
            let mut cursor = i + unit_len;
            loop {
                let mut next = cursor;
                while next < chars.len()
                    && (chars[next].is_whitespace() || matches!(chars[next], ',' | '，' | '、'))
                {
                    next += 1;
                }
                if next + unit_len <= chars.len() && &chars[next..next + unit_len] == pattern {
                    reps += 1;
                    cursor = next + unit_len;
                } else {
                    break;
                }
            }
            if reps >= 3 {
                out.extend_from_slice(pattern);
                i = cursor;
                collapsed = true;
                break;
            }
        }

        if !collapsed {
            out.push(chars[i]);
            i += 1;
        }
    }

    out.into_iter().collect::<String>().trim().to_string()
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

    #[test]
    fn detects_and_rejects_qwen3_hotword_list_leak() {
        let hw = "耶穌基督,聖靈,阿們,哈利路亞,洗腳禮,聖餐禮,施洗約翰,福音";
        // 外洩：整串熱詞被當字幕吐出
        assert_eq!(
            clean_asr_output_with_hotwords(
                "耶穌基督、聖靈、阿們、哈利路亞、洗腳禮、聖餐禮、施洗約翰",
                Some(hw)
            ),
            ""
        );
        // 正常講道句（即使包含兩個熱詞）不應被誤殺
        assert_eq!(
            clean_asr_output_with_hotwords(
                "今天我們在主裡思想耶穌基督設立洗腳禮的寶貴意義，感謝主。",
                Some(hw)
            ),
            "今天我們在主裡思想耶穌基督設立洗腳禮的寶貴意義，感謝主。"
        );
    }

    #[test]
    fn collapses_breeze_asr_repetition_loops() {
        let looped = "我們要感謝主，我們要感謝主，我們要感謝主，我們要感謝主，我們要感謝主";
        assert_eq!(collapse_repetitions(looped), "我們要感謝主");

        let exact_loop = "耶穌愛你耶穌愛你耶穌愛你耶穌愛你";
        assert_eq!(collapse_repetitions(exact_loop), "耶穌愛你");

        let normal = "阿們，阿們，感謝主賜下恩典。";
        assert_eq!(collapse_repetitions(normal), normal);
    }
}
