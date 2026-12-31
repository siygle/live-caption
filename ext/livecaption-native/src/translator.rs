use crate::asr::collapse_repetitions;
use crate::church::{apply_church_corrections, build_sermon_prompt_addon};
use crate::hardware::should_try_llm_gpu;
use crate::models::ModelManager;
use crate::types::{
    ChurchProfile, ComputePreference, SermonSettings, TargetLanguage, TranslatorProfile,
};
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use zhconv::{Variant, zhconv};

#[cfg(feature = "ai-engines")]
const LLM_CTX_SIZE: u32 = 1536;
#[cfg(feature = "ai-engines")]
const LLM_BATCH_CHUNK: usize = 512;
const LLM_MAX_NEW_TOKENS: usize = 128;

/// 零外部依賴的內嵌即時翻譯引擎（直接在 Rust 進程內連結 llama.cpp，不需安裝 Ollama 或外部伺服器）
pub struct EmbeddedTranslator {
    #[cfg(feature = "ai-engines")]
    backend: llama_cpp_2::llama_backend::LlamaBackend,
    #[cfg(feature = "ai-engines")]
    model: llama_cpp_2::model::LlamaModel,
    active_backend: String,
    model_name: String,
}

/// 常駐推論工作階段：
/// - 整個直播／聚會期間只建立一次 `LlamaContext` 與 `LlamaBatch`（避免每句重複配置記憶體）
/// - 快取「系統指令 + 講道設定 + 少樣本範例」的 KV-Cache Prefix，每句只需清空 Prefix 之後的 KV，
///   可大幅省下 60%–80% 前置 prefill 時間
pub struct TranslatorSession<'a> {
    translator: &'a EmbeddedTranslator,
    #[cfg(feature = "ai-engines")]
    ctx: llama_cpp_2::context::LlamaContext<'a>,
    #[cfg(feature = "ai-engines")]
    batch: llama_cpp_2::llama_batch::LlamaBatch<'a>,
    cached_prefix: Option<String>,
    cached_prefix_len: usize,
    recent_context: VecDeque<(String, String)>,
}

impl EmbeddedTranslator {
    pub fn load(
        models: &ModelManager,
        profile: TranslatorProfile,
        pref: ComputePreference,
    ) -> Result<Self> {
        let model_path = models.find_translator_gguf(profile).ok_or_else(|| {
            anyhow!(
                "尚未下載內嵌翻譯模型（GGUF），請在「模型管理」一鍵下載 Qwen2.5-3B 或 1.5B，或暫時切換為「純辨識」模式。"
            )
        })?;
        let model_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("GGUF")
            .to_string();

        #[cfg(feature = "ai-engines")]
        {
            use llama_cpp_2::llama_backend::LlamaBackend;
            use llama_cpp_2::model::LlamaModel;
            use llama_cpp_2::model::params::LlamaModelParams;

            let backend = LlamaBackend::init()
                .map_err(|e| anyhow!("初始化內嵌 llama.cpp 後端失敗：{e:?}"))?;

            let try_gpu = should_try_llm_gpu(pref);

            if try_gpu {
                let gpu_params = LlamaModelParams::default().with_n_gpu_layers(99);
                match LlamaModel::load_from_file(&backend, &model_path, &gpu_params) {
                    Ok(model) => {
                        let backend_label = default_gpu_backend_label().to_string();
                        tracing::info!(
                            "Embedded translator loaded on GPU ({backend_label}): {}",
                            model_path.display()
                        );
                        return Ok(Self {
                            backend,
                            model,
                            active_backend: format!("{backend_label} · {model_name}"),
                            model_name,
                        });
                    }
                    Err(err) => {
                        tracing::warn!(
                            "GPU offload failed ({err:?}), automatically falling back to CPU"
                        );
                    }
                }
            }

            // 自動安全降級至純 CPU 推論（n_gpu_layers = 0）
            let cpu_params = LlamaModelParams::default().with_n_gpu_layers(0);
            let model = LlamaModel::load_from_file(&backend, &model_path, &cpu_params)
                .map_err(|e| anyhow!("CPU 模式載入翻譯模型失敗：{e:?}"))?;

            tracing::info!("Embedded translator loaded on CPU: {}", model_path.display());
            Ok(Self {
                backend,
                model,
                active_backend: format!("CPU (embedded llama.cpp) · {model_name}"),
                model_name,
            })
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            let _ = (model_path, should_try_llm_gpu(pref));
            Err(anyhow!(
                "目前建置未啟用 `ai-engines` feature，無法載入內嵌翻譯模型。"
            ))
        }
    }

    pub fn active_backend(&self) -> &str {
        &self.active_backend
    }

    #[allow(dead_code)]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// 建立可重用 KV-Cache 的常駐翻譯工作階段
    pub fn start_session(&self) -> Result<TranslatorSession<'_>> {
        #[cfg(feature = "ai-engines")]
        {
            use llama_cpp_2::context::params::LlamaContextParams;
            use llama_cpp_2::llama_batch::LlamaBatch;
            use std::num::NonZeroU32;

            let threads = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 8) as i32)
                .unwrap_or(4);

            let ctx_params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(LLM_CTX_SIZE))
                .with_n_batch(LLM_BATCH_CHUNK as u32)
                .with_n_threads(threads)
                .with_n_threads_batch(threads);

            let ctx = self
                .model
                .new_context(&self.backend, ctx_params)
                .map_err(|e| anyhow!("建立常駐翻譯推論上下文失敗：{e:?}"))?;

            Ok(TranslatorSession {
                translator: self,
                ctx,
                batch: LlamaBatch::new(LLM_BATCH_CHUNK, 1),
                cached_prefix: None,
                cached_prefix_len: 0,
                recent_context: VecDeque::with_capacity(3),
            })
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            Ok(TranslatorSession {
                translator: self,
                cached_prefix: None,
                cached_prefix_len: 0,
                recent_context: VecDeque::with_capacity(3),
            })
        }
    }
}

impl<'a> TranslatorSession<'a> {
    pub fn active_backend(&self) -> &str {
        self.translator.active_backend()
    }

    #[allow(dead_code)]
    pub fn clear_context(&mut self) {
        self.recent_context.clear();
        self.cached_prefix = None;
        self.cached_prefix_len = 0;
        #[cfg(feature = "ai-engines")]
        {
            self.ctx.clear_kv_cache();
        }
    }

    /// 依主控端選擇的目標語言與講道模式進行即時口語校正與翻譯（自動命中 System Prompt KV-Cache）
    pub fn translate(
        &mut self,
        source_text: &str,
        target: TargetLanguage,
        sermon: &SermonSettings,
    ) -> Result<String> {
        let cleaned = source_text.trim();
        if cleaned.is_empty() || target == TargetLanguage::Passthrough {
            return Ok(apply_church_corrections(cleaned, sermon));
        }

        let prefix = build_chatml_prefix(target, sermon);

        #[cfg(feature = "ai-engines")]
        {
            let raw_out = self.generate_with_prefix_cache(&prefix, cleaned)?;
            let sanitized = sanitize_translation(&raw_out, cleaned, target);
            let guarded = guard_translation_sanity(&sanitized, cleaned, sermon);
            let final_text = apply_church_corrections(&guarded, sermon);
            self.push_context(cleaned.to_string(), final_text.clone());
            Ok(final_text)
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            let _ = prefix;
            Ok(apply_church_corrections(cleaned, sermon))
        }
    }

    #[cfg(feature = "ai-engines")]
    fn decode_tokens_range(
        &mut self,
        tokens: &[llama_cpp_2::token::LlamaToken],
        start_pos: i32,
        need_last_logits: bool,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }

        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + LLM_BATCH_CHUNK).min(total);
            self.batch.clear();
            for (local_i, tok) in tokens[offset..end].iter().enumerate() {
                let global_i = offset + local_i;
                let pos = start_pos + global_i as i32;
                let compute_logits = need_last_logits && global_i + 1 == total;
                self.batch
                    .add(*tok, pos, &[0], compute_logits)
                    .map_err(|e| anyhow!("寫入推論批次失敗：{e:?}"))?;
            }
            self.ctx
                .decode(&mut self.batch)
                .map_err(|e| anyhow!("翻譯模型前向推論失敗：{e:?}"))?;
            offset = end;
        }
        Ok(())
    }

    #[cfg(feature = "ai-engines")]
    fn prefill_prefix(&mut self, prefix: &str) -> Result<()> {
        self.ctx.clear_kv_cache();
        self.recent_context.clear();
        self.cached_prefix = None;
        self.cached_prefix_len = 0;

        let vocab = self.translator.model.vocab();
        let prefix_tokens = vocab.tokenize(prefix.as_bytes(), true, true);
        let max_prefix = (LLM_CTX_SIZE as usize).saturating_sub(LLM_MAX_NEW_TOKENS + 256);
        let capped = if prefix_tokens.len() > max_prefix {
            &prefix_tokens[..max_prefix]
        } else {
            &prefix_tokens[..]
        };

        self.decode_tokens_range(capped, 0, false)?;
        self.cached_prefix = Some(prefix.to_string());
        self.cached_prefix_len = capped.len();
        Ok(())
    }

    #[cfg(feature = "ai-engines")]
    fn generate_with_prefix_cache(&mut self, prefix: &str, source_text: &str) -> Result<String> {
        use llama_cpp_2::sampling::LlamaSampler;

        // 1) Prefix KV-Cache 檢查：目標語言或講道設定未變更時，保留已算好的系統指令 KV
        if self.cached_prefix.as_deref() != Some(prefix) || self.cached_prefix_len == 0 {
            self.prefill_prefix(prefix)?;
        } else {
            let rm_ok = self
                .ctx
                .clear_kv_cache_seq(Some(0), Some(self.cached_prefix_len as u32), None)
                .unwrap_or(false);
            if !rm_ok {
                self.prefill_prefix(prefix)?;
            }
        }

        // 2) 組合動態後半段（近期 2 句上下文 + 當前輸入），並確保不超過 n_ctx
        let vocab = self.translator.model.vocab();
        let mut suffix = build_chatml_suffix(source_text, &self.recent_context);
        let mut suffix_tokens = vocab.tokenize(suffix.as_bytes(), false, true);

        let max_prompt_tokens = (LLM_CTX_SIZE as usize).saturating_sub(LLM_MAX_NEW_TOKENS + 8);
        while self.cached_prefix_len + suffix_tokens.len() > max_prompt_tokens
            && !self.recent_context.is_empty()
        {
            self.recent_context.pop_front();
            suffix = build_chatml_suffix(source_text, &self.recent_context);
            suffix_tokens = vocab.tokenize(suffix.as_bytes(), false, true);
        }

        if suffix_tokens.is_empty() {
            return Ok(String::new());
        }

        if self.cached_prefix_len + suffix_tokens.len() > max_prompt_tokens {
            let keep = max_prompt_tokens.saturating_sub(self.cached_prefix_len);
            if keep == 0 {
                return Ok(source_text.to_string());
            }
            suffix_tokens.truncate(keep);
        }

        self.decode_tokens_range(&suffix_tokens, self.cached_prefix_len as i32, true)?;

        // 3) 貪婪解碼輸出單行字幕
        let mut sampler = LlamaSampler::greedy();
        let mut n_cur = (self.cached_prefix_len + suffix_tokens.len()) as i32;
        let mut out_bytes: Vec<u8> = Vec::with_capacity(256);

        for _ in 0..LLM_MAX_NEW_TOKENS {
            let token = sampler.sample(&self.ctx, self.batch.n_tokens() - 1);
            if vocab.is_eog(token) {
                break;
            }

            vocab.detokenize_into(&[token], &mut out_bytes, true, false);
            if out_bytes.ends_with(b"\n") && out_bytes.len() > 2 {
                break;
            }

            if n_cur as usize + 1 >= LLM_CTX_SIZE as usize {
                break;
            }

            self.batch.clear();
            self.batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| anyhow!("寫入生成 token 失敗：{e:?}"))?;
            n_cur += 1;

            self.ctx
                .decode(&mut self.batch)
                .map_err(|e| anyhow!("翻譯解碼失敗：{e:?}"))?;
        }

        Ok(String::from_utf8_lossy(&out_bytes).into_owned())
    }

    fn push_context(&mut self, src: String, dst: String) {
        if self.recent_context.len() >= 2 {
            self.recent_context.pop_front();
        }
        self.recent_context.push_back((src, dst));
    }
}

#[cfg(feature = "ai-engines")]
fn default_gpu_backend_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "Metal (embedded llama.cpp)"
    }
    #[cfg(target_os = "windows")]
    {
        if cfg!(feature = "cuda") {
            "CUDA (embedded llama.cpp)"
        } else {
            "Vulkan GPU (embedded llama.cpp)"
        }
    }
    #[cfg(target_os = "linux")]
    {
        if cfg!(feature = "cuda") {
            "CUDA (embedded llama.cpp)"
        } else {
            "Vulkan GPU (embedded llama.cpp)"
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        "CPU (embedded llama.cpp)"
    }
}

/// 組合固定可快取的前綴（System Prompt + 講道設定 + Few-Shot 範例）
pub fn build_chatml_prefix(target: TargetLanguage, sermon: &SermonSettings) -> String {
    let base_system = match target {
        TargetLanguage::Mandarin => {
            "你是台灣現場即時口譯與字幕校對專家。輸入為華語或台語華語夾雜的語音辨識文字。\
             【最小幅度校正原則】：若輸入已經是華語，只修正明顯同音錯字與標點，盡量保持原詞原句，絕對不可任意改寫、增刪原意或替換專有名詞；若輸入包含台語，再忠實譯為自然流暢的台灣繁體中文（不可使用簡體字）。\
             嚴格規則：只輸出校正／翻譯後的繁體中文單行字幕，絕對不要加引號、解釋、註解或前綴。"
        }
        TargetLanguage::Taigi => {
            "你是台灣台語現場即時字幕專家。輸入為華語或台語華語夾雜的語音辨識文字。\
             請將內容忠實轉譯為道地的台灣台語，並一律使用教育部推薦台語漢字書寫（例如：逐家、今仔日、毋是、啥物、遮爾、佗位、按呢、敢有、足歡喜），不可增刪或扭曲原意。\
             嚴格規則：只輸出台語漢字單行字幕，不要輸出華語原句，不要加羅馬拼音、注音、引號或任何說明。"
        }
        TargetLanguage::Passthrough => "請原樣輸出輸入文字，不要修改。",
    };

    let sermon_addon = build_sermon_prompt_addon(sermon, target);
    let system_prompt = if sermon_addon.is_empty() {
        base_system.to_string()
    } else {
        format!("{base_system}\n{sermon_addon}")
    };

    let examples: &[(&str, &str)] = match (target, sermon.profile) {
        (TargetLanguage::Mandarin, ChurchProfile::Presbyterian) => &[
            (
                "逐家平安，今仔日咱欲來看羅馬樹第八章，求聖靈帶領，阿門。",
                "大家平安，今天我們要來看羅馬書第八章，求聖神帶領，阿們。",
            ),
            (
                "主耶穌用寶血洗淨我們的罪，賜給我們永生。",
                "主耶穌用寶血洗淨我們的罪，賜給我們永生。",
            ),
        ],
        (TargetLanguage::Mandarin, ChurchProfile::MandarinChurch) => &[
            (
                "逐家平安，今仔日咱欲來看羅馬樹第八章，求聖神帶領，阿門。",
                "大家平安，今天我們要來看羅馬書第八章，求聖靈帶領，阿們。",
            ),
            (
                "耶穌說我若不洗你的腳，你就與我無關，寶血洗淨我們的罪。",
                "耶穌說我若不洗你的腳，你就與我無關，寶血洗淨我們的罪。",
            ),
        ],
        (TargetLanguage::Mandarin, ChurchProfile::General) => &[
            (
                "逐家好，今仔日天氣真好，我欲去菜市仔買菜。",
                "大家好，今天天氣真好，我要去菜市場買菜。",
            ),
            ("遮爾貴喔，會使算較俗一點仔無？", "這麼貴喔，可以算便宜一點嗎？"),
        ],
        (TargetLanguage::Taigi, ChurchProfile::Presbyterian) => &[
            (
                "大家平安，今天我們一起來讀羅馬書第八章，求神帶領。",
                "逐家平安，今仔日咱做伙來讀羅馬書第八章，求上帝帶領。",
            ),
            (
                "感謝主耶穌的恩典，願聖靈與我們同在，阿們。",
                "感謝主耶穌的恩典，願聖神佮咱同在，阿們。",
            ),
        ],
        (TargetLanguage::Taigi, ChurchProfile::MandarinChurch) => &[
            (
                "大家平安，今天我們一起來讀羅馬書第八章，求神帶領。",
                "逐家平安，今仔日咱做伙來讀羅馬書第八章，求神帶領。",
            ),
            (
                "感謝主耶穌的恩典，願聖靈與我們同在，阿們。",
                "感謝主耶穌的恩典，願聖靈佮咱同在，阿們。",
            ),
        ],
        (TargetLanguage::Taigi, ChurchProfile::General) => &[
            ("大家好，今天很高興來到這裡。", "逐家好，今仔日足歡喜來到遮。"),
            ("請問這個東西多少錢？", "請問這个物件偌濟錢？"),
        ],
        (TargetLanguage::Passthrough, _) => &[],
    };

    let mut prompt = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
    for (ex_in, ex_out) in examples {
        prompt.push_str(&format!(
            "<|im_start|>user\n{ex_in}<|im_end|>\n<|im_start|>assistant\n{ex_out}<|im_end|>\n"
        ));
    }
    prompt
}

/// 組合每句變動的後半段提示詞（近期上下文 + 當前輸入）
pub fn build_chatml_suffix(
    source_text: &str,
    recent_context: &VecDeque<(String, String)>,
) -> String {
    let mut suffix = String::new();
    for (prev_src, prev_dst) in recent_context {
        suffix.push_str(&format!(
            "<|im_start|>user\n{prev_src}<|im_end|>\n<|im_start|>assistant\n{prev_dst}<|im_end|>\n"
        ));
    }
    suffix.push_str(&format!(
        "<|im_start|>user\n{source_text}<|im_end|>\n<|im_start|>assistant\n"
    ));
    suffix
}

pub fn sanitize_translation(raw: &str, fallback: &str, target: TargetLanguage) -> String {
    let cleaned = raw
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .trim_matches(|c| c == '"' || c == '「' || c == '」')
        .trim()
        .to_string();

    let text = if cleaned.is_empty() {
        fallback
    } else {
        cleaned.as_str()
    };

    let deduped = collapse_repetitions(text);

    // 確保 100% 輸出繁體中文：
    // - 華語／純辨識：採台灣繁體中文＋台灣慣用詞（ZhTW）
    // - 台語台文：採標準繁體字形（ZhHant），完整保留台語用字
    match target {
        TargetLanguage::Taigi => zhconv(&deduped, Variant::ZhHant),
        TargetLanguage::Mandarin | TargetLanguage::Passthrough => {
            crate::asr::to_taiwan_traditional(&deduped)
        }
    }
}

/// 防護小型翻譯 LLM（如 1.5B）在講道場合出現嚴重幻覺、暴增輸出或替換關鍵聖禮／地名
pub fn guard_translation_sanity(
    translated: &str,
    source: &str,
    sermon: &SermonSettings,
) -> String {
    let src_len = source.chars().count();
    let out_len = translated.chars().count();

    if out_len == 0 {
        return source.to_string();
    }

    // 防護 1：譯文長度異常暴增（超過原文 2 倍 + 16 字，極高機率是小模型開始自言自語或腦補解釋）
    if src_len >= 6 && out_len > src_len * 2 + 16 {
        tracing::warn!(
            "Rejected hallucinated LLM expansion (src={src_len} chars, out={out_len} chars)"
        );
        return source.to_string();
    }

    // 防護 2：講道模式保護關鍵聖禮與地名不被小模型亂替換（如實測「洗腳」→「洗禮」、「亞細亞」→「羅馬」）
    if sermon.profile.is_sermon_mode() {
        if source.contains("洗腳") && !translated.contains("洗腳") && translated.contains("洗禮") {
            return translated.replace("洗禮", "洗腳");
        }
        if source.contains("亞細亞") && !translated.contains("亞細亞") && translated.contains("羅馬") {
            return translated.replace("羅馬", "亞細亞");
        }
    }

    translated.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_clean_chatml_prompt_for_taigi_mandarin_and_sermon_mode() {
        let general = SermonSettings::default();
        let p_zh = build_chatml_prefix(TargetLanguage::Mandarin, &general);
        assert!(p_zh.contains("最小幅度校正原則"));

        let p_tw = build_chatml_prefix(TargetLanguage::Taigi, &general);
        assert!(p_tw.contains("教育部推薦台語漢字"));

        let sermon = SermonSettings {
            profile: ChurchProfile::Presbyterian,
            sermon_context: "羅馬書 8:1-17".to_string(),
            custom_terms: "陳大衛牧師".to_string(),
        };
        let p_sermon = build_chatml_prefix(TargetLanguage::Mandarin, &sermon);
        assert!(p_sermon.contains("長老教會"));
        assert!(p_sermon.contains("羅馬書 8:1-17"));
        assert!(p_sermon.contains("陳大衛牧師"));

        let suffix = build_chatml_suffix("逐家平安", &VecDeque::new());
        assert!(suffix.contains("逐家平安"));
    }

    #[test]
    fn sanitizes_llm_output_and_guards_sermon_terms() {
        assert_eq!(
            sanitize_translation(
                "  「大家好，今天天气真好，欢迎测试视频软件」<|im_end|>\n多餘說明",
                "原文",
                TargetLanguage::Mandarin
            ),
            "大家好，今天天氣真好，歡迎測試影片軟體"
        );
        assert_eq!(
            sanitize_translation("   ", "原文保留", TargetLanguage::Mandarin),
            "原文保留"
        );
        assert_eq!(
            sanitize_translation("逐家好，今仔日足欢喜来到遮", "原文", TargetLanguage::Taigi),
            "逐家好，今仔日足歡喜來到遮"
        );

        let sermon = SermonSettings {
            profile: ChurchProfile::MandarinChurch,
            ..Default::default()
        };
        assert_eq!(
            guard_translation_sanity("今天講洗禮的意義", "今天講洗腳的意義", &sermon),
            "今天講洗腳的意義"
        );
        assert_eq!(
            guard_translation_sanity("寫信給羅馬七家教會", "寫信給亞細亞七家教會", &sermon),
            "寫信給亞細亞七家教會"
        );
        assert_eq!(
            guard_translation_sanity(
                "這是一段模型自己腦補編造出來的超長解釋文字內容而且遠遠超過原本簡短的語句長度非常不合理",
                "今天感謝主恩典",
                &sermon
            ),
            "今天感謝主恩典"
        );
    }

    #[test]
    #[ignore]
    fn smoke_test_local_qwen_translation_with_kv_cache() {
        let models = ModelManager::new();
        let profile = models.default_translator_profile();
        let tr = EmbeddedTranslator::load(&models, profile, ComputePreference::Auto)
            .expect("expected local GGUF model to load");
        let mut session = tr.start_session().expect("session init failed");
        let sermon = SermonSettings {
            profile: ChurchProfile::Presbyterian,
            sermon_context: "羅馬書 8:1-17".to_string(),
            custom_terms: "恩典教會".to_string(),
        };

        let t0 = std::time::Instant::now();
        let zh1 = session
            .translate(
                "逐家平安，今仔日咱欲來看羅馬樹第八章，求聖靈帶領，阿門。",
                TargetLanguage::Mandarin,
                &sermon,
            )
            .expect("first translation failed");
        let d1 = t0.elapsed();

        let t1 = std::time::Instant::now();
        let zh2 = session
            .translate(
                "感謝神賜予咱遮爾大的恩典，咱做伙來祈禱。",
                TargetLanguage::Mandarin,
                &sermon,
            )
            .expect("second cached translation failed");
        let d2 = t1.elapsed();

        println!("Backend: {}", tr.active_backend());
        println!("1st (cold prefix, {d1:?}): {zh1}");
        println!("2nd (KV-cache hit, {d2:?}): {zh2}");
        assert!(!zh1.trim().is_empty());
        assert!(!zh2.trim().is_empty());
    }
}
