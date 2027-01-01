use crate::asr::{collapse_repetitions, has_meaningful_speech_content};
use crate::church::{apply_church_corrections, build_sermon_prompt_addon};
#[cfg(feature = "ai-engines")]
use crate::hardware::compute_ai_threads;
use crate::hardware::should_try_llm_gpu;
use crate::models::ModelManager;
use crate::types::{
    ChurchProfile, ComputePreference, ResourceMode, SermonSettings, TargetLanguage,
    TranslatorProfile,
};
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use zhconv::{Variant, zhconv};

#[cfg(feature = "ai-engines")]
const LLM_CTX_SIZE: u32 = 1536;
#[cfg(feature = "ai-engines")]
const LLM_BATCH_CHUNK: usize = 512;
#[cfg(feature = "ai-engines")]
const LLM_MAX_NEW_TOKENS_CAP: usize = 128;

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
        let _model_name = model_path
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
                            active_backend: format!("{backend_label} · {_model_name}"),
                            model_name: _model_name,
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
                active_backend: format!("CPU (embedded llama.cpp) · {_model_name}"),
                model_name: _model_name,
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

    /// 建立可重用 KV-Cache 的常駐翻譯工作階段（依系統資源模式配置 CPU 執行緒數）
    pub fn start_session(&self, resource_mode: ResourceMode) -> Result<TranslatorSession<'_>> {
        #[cfg(feature = "ai-engines")]
        {
            use llama_cpp_2::context::params::LlamaContextParams;
            use llama_cpp_2::llama_batch::LlamaBatch;
            use std::num::NonZeroU32;

            let (_, _, threads) = compute_ai_threads(resource_mode);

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
                recent_context: VecDeque::with_capacity(2),
            })
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            let _ = resource_mode;
            Ok(TranslatorSession {
                translator: self,
                cached_prefix: None,
                cached_prefix_len: 0,
                recent_context: VecDeque::with_capacity(2),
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
        if !has_meaningful_speech_content(cleaned) {
            return Ok(String::new());
        }
        // Issue #16：極短單詞（1～2 個實質字，如「是」「對」「嗯」「阿們」）不送小模型，
        // 避免 LLM 將其當作對話回覆並幻覺出「好的，十九日才有說。」
        if target == TargetLanguage::Passthrough || is_too_short_for_llm(cleaned) {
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
        let max_prefix = (LLM_CTX_SIZE as usize).saturating_sub(LLM_MAX_NEW_TOKENS_CAP + 256);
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

        // 2) 組合動態後半段（僅保留前 1 句上下文以減半純 CPU prefill 負擔）
        let vocab = self.translator.model.vocab();
        let mut suffix = build_chatml_suffix(source_text, &self.recent_context);
        let mut suffix_tokens = vocab.tokenize(suffix.as_bytes(), false, true);

        // 依輸入長度動態限制生成 token 上限，防止小模型在短句上廢話拖慢 CPU 延遲
        let max_new_tokens = (source_text.chars().count() * 2 + 24).clamp(32, LLM_MAX_NEW_TOKENS_CAP);
        let max_prompt_tokens = (LLM_CTX_SIZE as usize).saturating_sub(max_new_tokens + 8);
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

        for _ in 0..max_new_tokens {
            let token = sampler.sample(&self.ctx, self.batch.n_tokens() - 1);
            if vocab.is_eog(token) {
                break;
            }

            vocab.detokenize_into(&[token], &mut out_bytes, true, false);
            if out_bytes.ends_with(b"\n") && out_bytes.len() > 2 {
                // 若第一行是 LLM 前言（例如「以下是校正後的文字：」），先放行讓它把下一行正文吐完
                let preview = String::from_utf8_lossy(&out_bytes);
                let first_line = preview.lines().next().unwrap_or("").trim();
                if !is_llm_meta_preamble(first_line) || preview.lines().count() >= 2 {
                    break;
                }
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

    #[allow(dead_code)]
    fn push_context(&mut self, src: String, dst: String) {
        // 僅保留前 1 句對話上下文，兼顧人稱連貫並將純 CPU 逐句未快取 prefill 減半
        while self.recent_context.len() >= 1 {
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

/// 組合固定可快取的前綴（System Prompt + 精簡講道設定 + Few-Shot 範例）
pub fn build_chatml_prefix(target: TargetLanguage, sermon: &SermonSettings) -> String {
    let base_system = match target {
        TargetLanguage::Mandarin => {
            "你是台灣即時字幕校對口譯。最小幅度校正原則：若輸入已是華語，僅修明顯同音錯字與標點、不改寫原句；含台語則忠實譯為台灣繁體中文。只輸出單行字幕，嚴禁任何前言、解釋或引號。"
        }
        TargetLanguage::Taigi => {
            "你是台灣台語即時字幕口譯。忠實譯為道地台語並使用教育部台語漢字（如逐家、今仔日、毋是、啥物、遮爾、佗位）。只輸出單行台語漢字，不加拼音、前言或說明。"
        }
        TargetLanguage::Passthrough => "原樣輸出輸入文字。",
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

/// 偵測小模型偶發輸出的「助手前言／拒絕回覆」（例如「請稍等，我會幫您校正。以下是校正後的文字：」）
pub fn is_llm_meta_preamble(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return true;
    }
    const META_MARKERS: &[&str] = &[
        "請稍等",
        "我會幫您",
        "以下是校正",
        "以下是翻譯",
        "校正後的文字",
        "翻譯結果",
        "翻譯如下",
        "對不起，我無法",
        "抱歉，我無法",
        "無法辨識",
        "無法翻譯",
        "無法校正",
        "請提供更清晰",
        "作為一個",
        "Here is the",
        "Sure,",
    ];
    if META_MARKERS.iter().any(|m| t.contains(m)) {
        return true;
    }
    // 例如單純以「校正：」或「譯文：」結尾而沒有正文
    t.chars().count() <= 14 && (t.ends_with('：') || t.ends_with(':'))
}

fn strip_inline_label_prefix(line: &str) -> &str {
    const PREFIXES: &[&str] = &[
        "校正後的文字：",
        "校正後：",
        "校正結果：",
        "翻譯結果：",
        "翻譯如下：",
        "翻譯：",
        "字幕：",
        "譯文：",
    ];
    let mut cur = line.trim();
    for p in PREFIXES {
        if let Some(rest) = cur.strip_prefix(p) {
            cur = rest.trim();
        }
    }
    cur
}

/// 檢查是否為極短口語回應（僅 1～2 個中英數字，如「是」「對」「好」「阿們」），送 LLM 容易誘發對話幻覺
pub fn is_too_short_for_llm(text: &str) -> bool {
    let meaningful = text
        .chars()
        .filter(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(c))
        .count();
    meaningful <= 2
}

fn strip_unauthorized_conversational_prefix<'a>(line: &'a str, source: &str) -> &'a str {
    const CONV_PREFIXES: &[(&str, &str)] = &[
        ("好的，", "好"),
        ("好的,", "好"),
        ("好的。", "好"),
        ("好，", "好"),
        ("好,", "好"),
        ("當然，", "當然"),
        ("當然,", "當然"),
        ("沒問題，", "沒問題"),
        ("明白，", "明白"),
        ("了解，", "了解"),
        ("收到，", "收到"),
    ];
    let src_trim = source.trim();
    let mut cur = line.trim();
    for &(prefix, src_guard) in CONV_PREFIXES {
        if let Some(rest) = cur.strip_prefix(prefix) {
            if !src_trim.starts_with(src_guard) {
                cur = rest.trim();
            }
        }
    }
    cur
}

pub fn sanitize_translation(raw: &str, fallback: &str, target: TargetLanguage) -> String {
    let stripped = raw
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "");

    // 逐行挑選真正有內容的正文，跳過 LLM 助手前言（如「請稍等…」「好的，…」）
    let mut candidate: Option<String> = None;
    for raw_line in stripped.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let after_prefix = strip_inline_label_prefix(trimmed);
        let unquoted = after_prefix
            .trim_matches(|c| c == '"' || c == '「' || c == '」')
            .trim();
        if unquoted.is_empty() || is_llm_meta_preamble(unquoted) {
            continue;
        }
        let without_conv = strip_unauthorized_conversational_prefix(unquoted, fallback);
        if without_conv.is_empty()
            || is_llm_meta_preamble(without_conv)
            || !has_meaningful_speech_content(without_conv)
        {
            continue;
        }
        candidate = Some(without_conv.to_string());
        break;
    }

    let text = match candidate {
        Some(c) => c,
        None => {
            if !has_meaningful_speech_content(fallback) {
                return String::new();
            }
            fallback.trim().to_string()
        }
    };

    let deduped = collapse_repetitions(&text);
    if !has_meaningful_speech_content(&deduped) {
        return String::new();
    }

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

/// 防護小型翻譯 LLM（如 1.5B）在講道場合出現嚴重幻覺、暴增輸出或替換關鍵聖禮／時間／地名
pub fn guard_translation_sanity(
    translated: &str,
    source: &str,
    sermon: &SermonSettings,
) -> String {
    if !has_meaningful_speech_content(translated) {
        return if has_meaningful_speech_content(source) {
            source.to_string()
        } else {
            String::new()
        };
    }

    let src_len = source.chars().count();
    let out_len = translated.chars().count();

    // 防護 1：譯文長度異常暴增（極高機率是小模型開始自言自語或對短句腦補解釋）
    if (src_len >= 6 && out_len > src_len * 2 + 16)
        || (src_len > 0 && src_len < 6 && out_len > src_len * 3 + 6)
    {
        tracing::warn!(
            "Rejected hallucinated LLM expansion (src={src_len} chars, out={out_len} chars)"
        );
        return source.to_string();
    }

    // 防護 2：講道模式保護關鍵聖禮、時間與地名不被小模型亂替換
    if sermon.profile.is_sermon_mode() {
        let mut out = translated.to_string();
        if source.contains("洗腳") && !out.contains("洗腳") && out.contains("洗禮") {
            out = out.replace("洗禮", "洗腳");
        }
        if source.contains("亞細亞") && !out.contains("亞細亞") && out.contains("羅馬") {
            out = out.replace("羅馬", "亞細亞");
        }
        if source.contains("申初") && !out.contains("申初") && out.contains("升天") {
            out = out.replace("升天", "申初");
        }
        return out;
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
        assert!(p_tw.contains("教育部台語漢字"));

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
    fn sanitizes_llm_output_preambles_repetitions_and_guards_sermon_terms() {
        assert_eq!(
            sanitize_translation(
                "  「大家好，今天天气真好，欢迎测试视频软件」<|im_end|>\n多餘說明",
                "原文",
                TargetLanguage::Mandarin
            ),
            "大家好，今天天氣真好，歡迎測試影片軟體"
        );
        // Issue #8：純助手前言應回退原 ASR 文字
        assert_eq!(
            sanitize_translation(
                "請稍等，我會幫您校正。以下是校正後的文字：",
                "下好燈，洗一滴。",
                TargetLanguage::Mandarin
            ),
            "下好燈，洗一滴。"
        );
        // 若前言之後有正文行，應取正文行
        assert_eq!(
            sanitize_translation(
                "以下是校正後的文字：\n我們今天查考約翰福音。",
                "原本文字",
                TargetLanguage::Mandarin
            ),
            "我們今天查考約翰福音。"
        );
        // Issue #8：翻譯階段產生的兩次長句重複應自動收斂
        assert_eq!(
            sanitize_translation(
                "我們請看第一節第一站記載說，我們請看第一節第一站記載說，",
                "我們請看第一節第一站記載說",
                TargetLanguage::Mandarin
            ),
            "我們請看第一節第一站記載說，"
        );
        // Issue #16：過濾未出現於原文的「好的，／當然，」開頭前言；極短單詞跳過 LLM
        assert_eq!(
            sanitize_translation("好的，今天我們查考約翰福音。", "今天我們查考約翰福音", TargetLanguage::Mandarin),
            "今天我們查考約翰福音。"
        );
        assert_eq!(
            sanitize_translation("好的，我們一起禱告。", "好的，我們一起禱告", TargetLanguage::Mandarin),
            "好的，我們一起禱告。"
        );
        assert!(is_too_short_for_llm("是"));
        assert!(is_too_short_for_llm("阿們。"));
        assert!(!is_too_short_for_llm("感謝主恩典"));
        // Issue #8：純符號字幕應過濾為空
        assert_eq!(
            sanitize_translation("- - -", "- - -", TargetLanguage::Mandarin),
            ""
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
            guard_translation_sanity("那時約有升天", "那時約有申初", &sermon),
            "那時約有申初"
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
        let mut session = tr
            .start_session(ResourceMode::Friendly)
            .expect("session init failed");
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
