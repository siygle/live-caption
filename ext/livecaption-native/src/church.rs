//! 基督教聚會講道專用詞彙、Qwen3-ASR 熱詞注入、零延遲常見諧音校正與宗派用語設定。

use crate::types::{ChurchProfile, SermonSettings, TargetLanguage};

/// 高頻核心聖經書卷與教會講道關鍵詞（維持精煉，避免塞爆 Qwen3-ASR 系統熱詞長度）
const CORE_SERMON_HOTWORDS: &[&str] = &[
    "耶穌基督",
    "主耶穌",
    "耶和華",
    "上帝",
    "聖靈",
    "聖神",
    "阿們",
    "哈利路亞",
    "以馬內利",
    "和散那",
    "創世記",
    "出埃及記",
    "利未記",
    "申命記",
    "詩篇",
    "箴言",
    "以賽亞書",
    "耶利米書",
    "但以理書",
    "馬太福音",
    "馬可福音",
    "路加福音",
    "約翰福音",
    "使徒行傳",
    "羅馬書",
    "哥林多前書",
    "哥林多後書",
    "加拉太書",
    "以弗所書",
    "腓立比書",
    "歌羅西書",
    "帖撒羅尼迦前書",
    "提摩太前書",
    "希伯來書",
    "雅各書",
    "彼得前書",
    "約翰一書",
    "啟示錄",
    "亞伯拉罕",
    "摩西",
    "大衛",
    "彼得",
    "保羅",
    "客西馬尼",
    "耶路撒冷",
    "法利賽人",
    "主日禮拜",
    "主日崇拜",
    "牧師",
    "長老",
    "執事",
    "救贖",
    "恩典",
    "悔改",
    "受洗",
    "聖餐",
    "十一奉獻",
    "十字架",
    "復活",
    "福音",
];

/// 講道語音辨識常見確定性錯字／諧音修正（零延遲，僅在啟用講道模式時套用）
const SERMON_FIXED_TYPOS: &[(&str, &str)] = &[
    ("阿門", "阿們"),
    ("耶蘇", "耶穌"),
    ("耶叔", "耶穌"),
    ("基都", "基督"),
    ("哈利路雅", "哈利路亞"),
    ("哈里路亞", "哈利路亞"),
    ("哈利魯亞", "哈利路亞"),
    ("耶和樺", "耶和華"),
    ("耶和滑", "耶和華"),
    ("以馬內力", "以馬內利"),
    ("以馬內莉", "以馬內利"),
    ("創世紀", "創世記"),
    ("申命紀", "申命記"),
    ("利未紀", "利未記"),
    ("馬泰福音", "馬太福音"),
    ("使圖行傳", "使徒行傳"),
    ("史徒行傳", "使徒行傳"),
    ("羅馬樹", "羅馬書"),
    ("羅馬疏", "羅馬書"),
    ("哥林多前樹", "哥林多前書"),
    ("哥林多後樹", "哥林多後書"),
    ("腓力比書", "腓立比書"),
    ("菲立比書", "腓立比書"),
    ("加拉泰書", "加拉太書"),
    ("以弗索書", "以弗所書"),
    ("以佛所書", "以弗所書"),
    ("歌羅西樹", "歌羅西書"),
    ("希伯來樹", "希伯來書"),
    ("啟示路", "啟示錄"),
    ("啟事錄", "啟示錄"),
    ("以賽雅書", "以賽亞書"),
    ("耶利米樹", "耶利米書"),
    ("客西馬泥", "客西馬尼"),
    ("客希馬尼", "客西馬尼"),
    ("法利塞人", "法利賽人"),
    ("法力賽人", "法利賽人"),
    ("十一奉線", "十一奉獻"),
    ("什一奉線", "十一奉獻"),
    ("什一奉獻", "十一奉獻"),
    ("弟兄姐妹", "弟兄姊妹"),
];

/// 長老教會／台語教會慣用複合詞正規化（避開「精神／神奇／神經」等非宗教詞）
const PRESBYTERIAN_SAFE_MAP: &[(&str, &str)] = &[
    ("聖靈", "聖神"),
    ("主日崇拜", "主日禮拜"),
    ("神的國", "上帝的國"),
    ("神的愛", "上帝的愛"),
    ("神的恩典", "上帝的恩典"),
    ("神的話", "上帝的話"),
    ("神的旨意", "上帝的旨意"),
    ("神的兒女", "上帝的兒女"),
    ("神的百姓", "上帝的百姓"),
    ("神的家", "上帝的家"),
    ("感謝神", "感謝上帝"),
    ("讚美神", "讚美上帝"),
    ("敬畏神", "敬畏上帝"),
    ("求神", "求上帝"),
    ("願神", "願上帝"),
];

/// 國語／一般教會慣用複合詞正規化
const MANDARIN_CHURCH_SAFE_MAP: &[(&str, &str)] = &[
    ("聖神", "聖靈"),
    ("弟兄姐妹", "弟兄姊妹"),
];

/// 將使用者的逗號／頓號／分號／換行詞彙列表切分成乾淨詞條
pub fn parse_terms(raw: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for part in raw.split(|c: char| {
        matches!(
            c,
            ',' | '，' | '、' | ';' | '；' | '\n' | '\r' | '\t' | '|' | '｜'
        )
    }) {
        let t = part.trim();
        if !t.is_empty() && !terms.iter().any(|existing| existing == t) {
            terms.push(t.to_string());
        }
    }
    terms
}

/// 產生供 `Qwen3-ASR` 使用的逗號分隔熱詞字串（使用者自訂詞與本日經文優先，再補核心聖經詞）
pub fn build_asr_hotwords(settings: &SermonSettings) -> Option<String> {
    let custom = parse_terms(&settings.custom_terms);
    let context_terms = parse_terms(&settings.sermon_context);

    if !settings.profile.is_sermon_mode() && custom.is_empty() && context_terms.is_empty() {
        return None;
    }

    let mut merged: Vec<String> = Vec::with_capacity(80);
    for t in custom.into_iter().chain(context_terms.into_iter()) {
        if t.chars().count() <= 24 && !merged.iter().any(|x| x == &t) {
            merged.push(t);
        }
    }

    if settings.profile.is_sermon_mode() {
        for &word in CORE_SERMON_HOTWORDS {
            if merged.len() >= 72 {
                break;
            }
            if !merged.iter().any(|x| x == word) {
                merged.push(word.to_string());
            }
        }
    }

    if merged.is_empty() {
        None
    } else {
        Some(merged.join(","))
    }
}

/// 零延遲講道錯字與宗派用語校正（可用於第一階段 ASR 草稿、純辨識與 LLM 輸出後處理）
pub fn apply_church_corrections(text: &str, settings: &SermonSettings) -> String {
    if !settings.profile.is_sermon_mode() || text.trim().is_empty() {
        return text.to_string();
    }

    let mut out = text.to_string();
    for &(from, to) in SERMON_FIXED_TYPOS {
        if out.contains(from) {
            out = out.replace(from, to);
        }
    }

    match settings.profile {
        ChurchProfile::Presbyterian => {
            for &(from, to) in PRESBYTERIAN_SAFE_MAP {
                if out.contains(from) {
                    out = out.replace(from, to);
                }
            }
        }
        ChurchProfile::MandarinChurch => {
            for &(from, to) in MANDARIN_CHURCH_SAFE_MAP {
                if out.contains(from) {
                    out = out.replace(from, to);
                }
            }
        }
        ChurchProfile::General => {}
    }

    out
}

/// 產生附加於內嵌翻譯 LLM 系統提示詞中的講道背景與宗派校正指示
pub fn build_sermon_prompt_addon(settings: &SermonSettings, target: TargetLanguage) -> String {
    let custom = parse_terms(&settings.custom_terms);
    let ctx = settings.sermon_context.trim();

    if !settings.profile.is_sermon_mode() && custom.is_empty() && ctx.is_empty() {
        return String::new();
    }

    let mut parts: Vec<String> = Vec::new();

    match settings.profile {
        ChurchProfile::Presbyterian => {
            let extra = if target == TargetLanguage::Taigi {
                "台語講道請優先採用台灣基督長老教會與台語聖經慣用漢字（如：上帝、聖神、耶穌基督、主日禮拜、祈禱、兄姊、恩典、救贖、阿們）。"
            } else {
                "此為台灣基督長老教會聚會講道。請特別校正聖經書卷名、人名地名與神學專詞諧音，並統一使用長老教會用語（上帝、聖神、主日禮拜、阿們）。"
            };
            parts.push(extra.to_string());
        }
        ChurchProfile::MandarinChurch => {
            let extra = if target == TargetLanguage::Taigi {
                "此為基督教聚會講道，請校正聖經書卷名、人名地名與教會專詞諧音（如：耶穌基督、聖靈、恩典、救贖、禱告、阿們）。"
            } else {
                "此為台灣基督教聚會講道。請依據和合本聖經校正聖經書卷名、人名地名與神學專詞諧音，並統一使用教會慣用語（神、聖靈、主日崇拜、弟兄姊妹、阿們）。"
            };
            parts.push(extra.to_string());
        }
        ChurchProfile::General => {}
    }

    if !ctx.is_empty() {
        parts.push(format!("本日講道主題／經文背景：{ctx}。"));
    }

    if !custom.is_empty() {
        parts.push(format!(
            "請優先採用以下專有名詞與用字：{}。",
            custom.join("、")
        ));
    }

    parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrects_common_sermon_homophones_and_presbyterian_terms() {
        let settings = SermonSettings {
            profile: ChurchProfile::Presbyterian,
            sermon_context: "羅馬書 8:1-17".to_string(),
            custom_terms: "陳大衛牧師, 恩典教會".to_string(),
        };

        let fixed = apply_church_corrections(
            "感謝神，我們今天讀羅馬樹，求聖靈帶領主日崇拜，精神很好，阿門。",
            &settings,
        );
        assert_eq!(
            fixed,
            "感謝上帝，我們今天讀羅馬書，求聖神帶領主日禮拜，精神很好，阿們。"
        );
    }

    #[test]
    fn leaves_general_mode_untouched() {
        let settings = SermonSettings::default();
        assert_eq!(
            apply_church_corrections("阿門 聖靈 創世紀", &settings),
            "阿門 聖靈 創世紀"
        );
        assert!(build_asr_hotwords(&settings).is_none());
    }

    #[test]
    fn builds_prioritized_hotwords_with_custom_terms_first() {
        let settings = SermonSettings {
            profile: ChurchProfile::MandarinChurch,
            sermon_context: "羅馬書 8:1-17；靠聖靈得勝".to_string(),
            custom_terms: "林牧師、台北真理堂".to_string(),
        };
        let hw = build_asr_hotwords(&settings).expect("hotwords should be generated");
        assert!(hw.starts_with("林牧師,台北真理堂,"));
        assert!(hw.contains("耶穌基督"));
        assert!(hw.contains("羅馬書"));
    }
}
