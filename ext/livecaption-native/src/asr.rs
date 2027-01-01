use crate::hardware::asr_provider_candidates;
#[cfg(feature = "ai-engines")]
use crate::hardware::compute_ai_threads;
#[cfg(feature = "ai-engines")]
use crate::models::AsrModelFiles;
use crate::models::ModelManager;
use crate::types::{AsrProfile, ComputePreference, ResourceMode};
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
        resource_mode: ResourceMode,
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
            let (whisper_threads, qwen_threads, _) = compute_ai_threads(resource_mode);
            let threads = match &files {
                AsrModelFiles::Whisper { .. } => whisper_threads,
                AsrModelFiles::Qwen3Asr { .. } => qwen_threads,
            };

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
            let _ = (pref, resource_mode, asr_provider_candidates(pref), normalized_hotwords);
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

    /// 辨識一段 16kHz 單聲道語音，回傳清理、防熱詞外洩、防異語幻覺與防重複迴圈後的繁體文字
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

/// 清理 Whisper / Breeze / Qwen3-ASR 常見雜訊、重複迴圈、異語幻覺與熱詞外洩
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
    if !has_meaningful_speech_content(cleaned) {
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

    // 防護 1：過濾多語 ASR 偶發的異語幻覺（如將華語誤辨成葡萄牙文／西班牙文／俄文／韓文等，保留中英夾雜）
    if is_unexpected_foreign_language(cleaned) {
        tracing::warn!("Filtered unexpected foreign-language ASR hallucination: {cleaned}");
        return String::new();
    }

    // 強制將簡體字即時轉換為台灣繁體中文與台灣常用詞
    let trad = to_taiwan_traditional(cleaned);

    // 防護 2：過濾 Qwen3-ASR 熱詞清單外洩（例如整串熱詞被當字幕吐出）
    if is_hotword_leak(&trad, active_hotwords) {
        tracing::warn!("Filtered Qwen3-ASR hotword-list leak: {trad}");
        return String::new();
    }

    // 防護 3：截斷／收斂 Breeze-ASR / Whisper 重複迴圈幻覺
    let deduped = collapse_repetitions(&trad);
    if !has_meaningful_speech_content(&deduped) {
        return String::new();
    }
    deduped
}

/// 檢查文字是否包含實質語言內容（過濾 `- - -`、`...`、`——` 等純符號／純標點輸出）
pub fn has_meaningful_speech_content(text: &str) -> bool {
    text.chars().any(|c| c.is_alphanumeric() || is_cjk_char(c))
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x3100..=0x312F
    )
}

/// 偵測在華語／台語場景中突然出現的異語幻覺（例如 Qwen3-ASR 辨識出葡萄牙文 `ponto o ato que irá em guerra, tá?`），
/// 同時完整保留台灣講者正常夾雜的英文詞句（如 `Zoom`、`Thank you`、`Amen`、`OK`）。
pub fn is_unexpected_foreign_language(text: &str) -> bool {
    let mut cjk_count = 0usize;
    let mut non_cjk_non_latin_script = 0usize;
    let mut accented_latin_count = 0usize;

    for c in text.chars() {
        if is_cjk_char(c) {
            cjk_count += 1;
        } else if c.is_alphabetic() {
            if c.is_ascii_alphabetic() {
                // ASCII 英文字母允許正常夾雜
            } else if matches!(c as u32, 0x00C0..=0x024F | 0x1E00..=0x1EFF) {
                // 帶變音符號的拉丁字母（葡／西／法／德／越語，如 á, é, í, ó, ú, ã, ç, ñ, ü）
                accented_latin_count += 1;
            } else {
                // 俄文、阿拉伯文、韓文、泰文、日文假名、希伯來文、天城文等
                non_cjk_non_latin_script += 1;
            }
        }
    }

    // 只要句子含中文漢字（例如台灣華語夾雜外語詞或人名），一律保留
    if cjk_count > 0 {
        return false;
    }

    // 1) 純非中非拉丁外語（俄／阿／韓／泰／日文假名等）>= 3 字直接濾除
    if non_cjk_non_latin_script >= 3 {
        return true;
    }

    // 2) 無漢字且出現非英文變音拉丁字元（如 `irá`、`tá?`、`não`、`está`）直接判定為非英語外文幻覺
    if accented_latin_count >= 1 {
        return true;
    }

    // 3) 無變音符號的純拉丁句：若命中 >= 2 個典型葡／西／法／德語功能詞，判定為異語幻覺
    const FOREIGN_LATIN_STOPWORDS: &[&str] = &[
        "que", "nao", "para", "com", "uma", "por", "esta", "isso", "voce", "ponto", "guerra",
        "los", "las", "del", "pero", "muy", "porque", "est", "les", "des", "pour", "avec", "une",
        "dans", "der", "die", "das", "und", "nicht", "ist", "ich",
    ];
    let foreign_hits = text
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| FOREIGN_LATIN_STOPWORDS.contains(&w.as_str()))
        .count();

    foreign_hits >= 2
}

/// 偵測 Qwen3-ASR 是否把熱詞清單（或其中連續子序列）當成辨識文字輸出
pub fn is_hotword_leak(text: &str, active_hotwords: Option<&str>) -> bool {
    let Some(hw_str) = active_hotwords else {
        return false;
    };
    // 先轉為台灣繁體並切分各種分隔符號，避免簡繁差異或空白分隔導致比對漏掉
    let normalized_hw = to_taiwan_traditional(hw_str);
    let terms: Vec<&str> = normalized_hw
        .split(|c: char| matches!(c, ',' | '，' | '、' | ';' | '；' | '\n' | '\r' | '\t') || c.is_whitespace())
        .map(str::trim)
        .filter(|t| t.chars().count() >= 2)
        .collect();
    if terms.len() < 3 {
        return false;
    }

    let mut matched_positions: Vec<(usize, usize, usize)> = Vec::new(); // (term_idx, byte_start, byte_end)
    let mut matched_chars = 0usize;
    for (idx, term) in terms.iter().enumerate() {
        if let Some(pos) = text.find(term) {
            matched_positions.push((idx, pos, pos + term.len()));
            matched_chars += term.chars().count();
        }
    }

    let matched_terms = matched_positions.len();
    if matched_terms < 3 {
        return false;
    }

    // 訊號 1：高覆蓋率（扣除標點與空白後，>= 45% 字元都屬於清單熱詞）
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
    if coverage >= 0.45 {
        return true;
    }

    // 訊號 2：逗號／頓號列舉模式（>= 3 個熱詞＋>= 2 個頓號／逗號且覆蓋率 >= 28%）
    if matched_terms >= 3 && list_separators >= 2 && coverage >= 0.28 {
        return true;
    }

    // 訊號 3：依出現位置排序，若偵測到 >= 3 個熱詞以極短間隔（<= 4 字元）連續串接（例如「洗腳禮、聖餐禮、浸禮」）
    // 無論前後是否夾雜其他講道文字，皆判定為熱詞外洩
    matched_positions.sort_by_key(|&(_, start, _)| start);
    let mut chain = 1usize;
    let mut prev_end = matched_positions[0].2;
    for &(_, start, end) in matched_positions.iter().skip(1) {
        if start >= prev_end {
            let gap_chars = text[prev_end..start].chars().count();
            if gap_chars <= 4 {
                chain += 1;
                if chain >= 3 {
                    return true;
                }
            } else {
                chain = 1;
            }
            prev_end = end;
        } else if end > prev_end {
            // 相鄰熱詞黏在一起或輕微重疊（如「真耶穌教會洗腳禮」）
            chain += 1;
            if chain >= 3 {
                return true;
            }
            prev_end = end;
        }
    }

    false
}

/// 偵測並收斂 ASR／LLM 常見的連續重複詞句迴圈：
/// - 單字連續重複 >= 5 次（如「啊啊啊啊啊」）→ 收斂為 1 字
/// - 短片語（2..=5 字）連續重複 >= 3 次 → 收斂為 1 次（保留正常的「阿們，阿們」強調）
/// - 較長子句（>= 6 字）連續重複 >= 2 次（如 LLM 重複整句「我們請看第一節…，我們請看第一節…」）→ 收斂為 1 次
pub fn collapse_repetitions(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    if chars.len() < 6 {
        return input.to_string();
    }

    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        // 1) 檢查單字連續鬼打牆（>= 5 次）
        let mut same_run = 1usize;
        while i + same_run < chars.len() && chars[i + same_run] == chars[i] {
            same_run += 1;
        }
        if same_run >= 5 {
            out.push(chars[i]);
            i += same_run;
            continue;
        }

        // 2) 檢查重複子句：短詞需 >= 3 次，長句（>= 6 字）>= 2 次即收斂
        let max_unit = ((chars.len() - i) / 2).min(40);
        let mut collapsed = false;
        for unit_len in 2..=max_unit {
            let min_reps = if unit_len >= 6 { 2 } else { 3 };
            if i + unit_len * min_reps > chars.len() {
                continue;
            }
            let pattern = &chars[i..i + unit_len];
            // 跳過全標點/空白或僅 1 個有效字的 pattern
            let meaningful = pattern
                .iter()
                .filter(|c| c.is_alphanumeric() || is_cjk_char(**c))
                .count();
            if meaningful < 2 {
                continue;
            }
            let mut reps = 1usize;
            let mut cursor = i + unit_len;
            loop {
                let mut next = cursor;
                while next < chars.len()
                    && (chars[next].is_whitespace() || matches!(chars[next], ',' | '，' | '、' | '。'))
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
            if reps >= min_reps {
                // 順便吃掉尾端重複帶出的殘餘逗號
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
    fn filters_known_silence_hallucinations_and_punctuation_only() {
        assert_eq!(clean_asr_output("  感謝觀看  "), "");
        assert_eq!(clean_asr_output(" - - - "), "");
        assert_eq!(clean_asr_output("……。，"), "");
        assert_eq!(clean_asr_output("  今仔日天氣真好  "), "今仔日天氣真好");
        assert_eq!(
            clean_asr_output("language Chinese<asr_text>大家好，今天来测试视频软件和网络字幕"),
            "大家好，今天來測試影片軟體和網路字幕"
        );
    }

    #[test]
    fn filters_unexpected_foreign_hallucinations_while_keeping_english() {
        // Issue #12 實測葡萄牙文誤辨
        assert_eq!(clean_asr_output("ponto o ato que irá em guerra, tá?"), "");
        // 俄文／韓文幻覺
        assert_eq!(clean_asr_output("привет как дела"), "");
        assert_eq!(clean_asr_output("안녕하세요 감사합니다"), "");
        // 保留正常中英夾雜與常見英文詞
        assert_eq!(
            clean_asr_output("今天我們用 Zoom 一起禱告，Amen"),
            "今天我們用 Zoom 一起禱告，Amen"
        );
        assert_eq!(clean_asr_output("Thank you, Amen"), "Thank you, Amen");
    }

    #[test]
    fn detects_and_rejects_qwen3_hotword_list_leak() {
        let hw = "耶穌基督,聖靈,阿們,哈利路亞,洗腳禮,聖餐禮,施洗約翰,福音";
        assert_eq!(
            clean_asr_output_with_hotwords(
                "耶穌基督、聖靈、阿們、哈利路亞、洗腳禮、聖餐禮、施洗約翰",
                Some(hw)
            ),
            ""
        );
        // Issue #14 實測外洩字串（含部分黏連與附在長句尾端的連續熱詞串）
        let tjc_hw = "真耶穌教會,洗腳禮,聖餐禮,浸禮,安息日,聖靈,靈恩,主所愛的門徒";
        assert_eq!(
            clean_asr_output_with_hotwords(
                "真耶穌教會洗腳禮、聖餐禮、浸禮、安息日、聖靈、靈恩、主所愛的門徒。",
                Some(tjc_hw)
            ),
            ""
        );
        assert_eq!(
            clean_asr_output_with_hotwords(
                "我們今天聚會一起禱告感謝主恩典，洗腳禮、聖餐禮、浸禮、安息日。",
                Some(tjc_hw)
            ),
            ""
        );
        assert_eq!(
            clean_asr_output_with_hotwords(
                "今天我們在主裡思想耶穌基督設立洗腳禮的寶貴意義，感謝主。",
                Some(hw)
            ),
            "今天我們在主裡思想耶穌基督設立洗腳禮的寶貴意義，感謝主。"
        );
    }

    #[test]
    fn collapses_breeze_and_llm_repetition_loops() {
        let looped = "我們要感謝主，我們要感謝主，我們要感謝主，我們要感謝主，我們要感謝主";
        assert_eq!(collapse_repetitions(looped), "我們要感謝主");

        // Issue #8 實測 LLM 兩次重複長句
        let twice = "我們請看第一節第一站記載說，我們請看第一節第一站記載說，";
        assert_eq!(collapse_repetitions(twice), "我們請看第一節第一站記載說，");

        let exact_loop = "耶穌愛你耶穌愛你耶穌愛你耶穌愛你";
        assert_eq!(collapse_repetitions(exact_loop), "耶穌愛你");

        // 正常兩次短強調不應被誤砍
        let normal = "阿們，阿們，感謝主賜下恩典。";
        assert_eq!(collapse_repetitions(normal), normal);
    }
}
