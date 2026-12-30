use crate::hardware::should_try_llm_gpu;
use crate::models::ModelManager;
use crate::types::{ComputePreference, TargetLanguage, TranslatorProfile};
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use zhconv::{Variant, zhconv};

/// 零外部依賴的內嵌即時翻譯引擎（直接在 Rust 進程內連結 llama.cpp，不需安裝 Ollama 或外部伺服器）
pub struct EmbeddedTranslator {
    #[cfg(feature = "ai-engines")]
    backend: llama_cpp_2::llama_backend::LlamaBackend,
    #[cfg(feature = "ai-engines")]
    model: llama_cpp_2::model::LlamaModel,
    active_backend: String,
    model_name: String,
    last_target: Option<TargetLanguage>,
    /// 保存最近幾句的翻譯上下文，維持人稱與主題連貫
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
                            last_target: None,
                            recent_context: VecDeque::with_capacity(4),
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
                last_target: None,
                recent_context: VecDeque::with_capacity(4),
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

    #[allow(dead_code)]
    pub fn clear_context(&mut self) {
        self.recent_context.clear();
    }

    /// 依主控端選擇的目標語言進行即時口語校正與翻譯
    pub fn translate(&mut self, source_text: &str, target: TargetLanguage) -> Result<String> {
        let cleaned = source_text.trim();
        if cleaned.is_empty() || target == TargetLanguage::Passthrough {
            return Ok(cleaned.to_string());
        }

        // 切換目標語言時清空歷史上下文，避免前一目標語言干擾模型輸出
        if self.last_target != Some(target) {
            self.recent_context.clear();
            self.last_target = Some(target);
        }

        let prompt = build_chatml_prompt(cleaned, target, &self.recent_context);

        #[cfg(feature = "ai-engines")]
        {
            let translated = self.generate(&prompt)?;
            let final_text = sanitize_translation(&translated, cleaned, target);
            self.push_context(cleaned.to_string(), final_text.clone());
            Ok(final_text)
        }

        #[cfg(not(feature = "ai-engines"))]
        {
            let _ = prompt;
            Ok(cleaned.to_string())
        }
    }

    #[cfg(feature = "ai-engines")]
    fn generate(&self, prompt: &str) -> Result<String> {
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::sampling::LlamaSampler;
        use std::num::NonZeroU32;

        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 8) as i32)
            .unwrap_or(4);

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(1024))
            .with_n_threads(threads)
            .with_n_threads_batch(threads);

        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| anyhow!("建立翻譯推論上下文失敗：{e:?}"))?;

        let vocab = self.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), true, true);

        if tokens.is_empty() {
            return Ok(String::new());
        }

        let mut batch = LlamaBatch::new(1024, 1);
        let last_idx = tokens.len() as i32 - 1;
        for (i, tok) in tokens.iter().enumerate() {
            let is_last = i as i32 == last_idx;
            batch
                .add(*tok, i as i32, &[0], is_last)
                .map_err(|e| anyhow!("寫入推論批次失敗：{e:?}"))?;
        }

        ctx.decode(&mut batch)
            .map_err(|e| anyhow!("翻譯模型前向推論失敗：{e:?}"))?;

        let mut sampler = LlamaSampler::greedy();
        let mut n_cur = batch.n_tokens();
        let max_new_tokens = 128;
        let mut out_bytes: Vec<u8> = Vec::with_capacity(256);

        for _ in 0..max_new_tokens {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            if vocab.is_eog(token) {
                break;
            }

            vocab.detokenize_into(&[token], &mut out_bytes, true, false);
            if out_bytes.ends_with(b"\n") && out_bytes.len() > 2 {
                break;
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| anyhow!("寫入生成 token 失敗：{e:?}"))?;
            n_cur += 1;

            ctx.decode(&mut batch)
                .map_err(|e| anyhow!("翻譯解碼失敗：{e:?}"))?;
        }

        Ok(String::from_utf8_lossy(&out_bytes).into_owned())
    }

    fn push_context(&mut self, src: String, dst: String) {
        if self.recent_context.len() >= 3 {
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

/// 組合適用於 Qwen2.5 / Breeze ChatML 格式的低延遲即時翻譯提示詞（含台灣繁體／台語漢字少樣本示範）
pub fn build_chatml_prompt(
    source_text: &str,
    target: TargetLanguage,
    recent_context: &VecDeque<(String, String)>,
) -> String {
    let (system_prompt, examples): (&str, &[(&str, &str)]) = match target {
        TargetLanguage::Mandarin => (
            "你是台灣現場即時口譯字幕專家。輸入為台語與華語夾雜的語音辨識文字。\
             請將內容精準、自然地轉寫並翻譯成流暢的「台灣繁體中文（華語）」，務必全程使用繁體中文字（不可使用簡體字）。\
             修正台語諧音錯字與語氣詞，保留原意。\
             嚴格規則：只輸出翻譯後的繁體中文單行字幕，絕對不要加引號、解釋、註解或前綴。",
            &[
                ("逐家好，今仔日天氣真好，我欲去菜市仔買菜。", "大家好，今天天氣真好，我要去菜市場買菜。"),
                ("遮爾貴喔，會使算較俗一點仔無？", "這麼貴喔，可以算便宜一點嗎？"),
            ],
        ),
        TargetLanguage::Taigi => (
            "你是台灣台語現場即時字幕專家。輸入為華語或台語華語夾雜的語音辨識文字。\
             請將內容自然轉譯為道地的台灣台語，並一律使用教育部推薦台語漢字書寫（例如：逐家、今仔日、毋是、啥物、遮爾、佗位、按呢、敢有、足歡喜）。\
             嚴格規則：只輸出台語漢字單行字幕，不要輸出華語原句，不要加羅馬拼音、注音、引號或任何說明。",
            &[
                ("大家好，今天很高興來到這裡。", "逐家好，今仔日足歡喜來到遮。"),
                ("請問這個東西多少錢？", "請問這个物件偌濟錢？"),
            ],
        ),
        TargetLanguage::Passthrough => ("請原樣輸出輸入文字，不要修改。", &[]),
    };

    let mut prompt = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
    for (ex_in, ex_out) in examples {
        prompt.push_str(&format!(
            "<|im_start|>user\n{ex_in}<|im_end|>\n<|im_start|>assistant\n{ex_out}<|im_end|>\n"
        ));
    }
    for (prev_src, prev_dst) in recent_context {
        prompt.push_str(&format!(
            "<|im_start|>user\n{prev_src}<|im_end|>\n<|im_start|>assistant\n{prev_dst}<|im_end|>\n"
        ));
    }
    prompt.push_str(&format!(
        "<|im_start|>user\n{source_text}<|im_end|>\n<|im_start|>assistant\n"
    ));
    prompt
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

    // 確保 100% 輸出繁體中文：
    // - 華語／純辨識：採台灣繁體中文＋台灣慣用詞（ZhTW）
    // - 台語台文：採標準繁體字形（ZhHant），完整保留台語用字
    match target {
        TargetLanguage::Taigi => zhconv(text, Variant::ZhHant),
        TargetLanguage::Mandarin | TargetLanguage::Passthrough => {
            crate::asr::to_taiwan_traditional(text)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_clean_chatml_prompt_for_taigi_and_mandarin() {
        let ctx = VecDeque::new();
        let p_zh = build_chatml_prompt("逐家好，今仔日真歡喜", TargetLanguage::Mandarin, &ctx);
        assert!(p_zh.contains("台灣繁體中文（華語）"));
        assert!(p_zh.contains("逐家好，今仔日真歡喜"));

        let p_tw = build_chatml_prompt("大家好，今天很開心", TargetLanguage::Taigi, &ctx);
        assert!(p_tw.contains("教育部推薦台語漢字"));
    }

    #[test]
    fn sanitizes_llm_output_and_converts_to_traditional_chinese() {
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
    }

    #[test]
    #[ignore]
    fn smoke_test_local_qwen_translation() {
        let models = ModelManager::new();
        let profile = models.default_translator_profile();
        let mut tr = EmbeddedTranslator::load(&models, profile, ComputePreference::Auto)
            .expect("expected local GGUF model to load");
        let zh = tr
            .translate("逐家好，今仔日天氣真好，我欲去菜市仔買菜。", TargetLanguage::Mandarin)
            .expect("mandarin translation failed");
        println!("Backend: {}", tr.active_backend());
        println!("Taigi -> Mandarin: {zh}");
        assert!(!zh.trim().is_empty());

        let tw = tr
            .translate("大家好，今天很高興來到這裡。", TargetLanguage::Taigi)
            .expect("taigi translation failed");
        println!("Mandarin -> Taigi: {tw}");
        assert!(!tw.trim().is_empty());
    }
}
