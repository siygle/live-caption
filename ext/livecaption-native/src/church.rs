//! 基督教聚會講道專用詞彙、精簡 Qwen3-ASR 熱詞注入、零延遲常見諧音校正與宗派用語設定。

use crate::types::{ChurchProfile, SermonSettings, TargetLanguage};

/// 精簡高頻熱詞（嚴格控制在 8 個以內、約 25 tokens，避免 Qwen3-ASR 0.6B 把長熱詞清單當成字幕輸出）
const COMPACT_PRESBYTERIAN_HOTWORDS: &[&str] = &[
    "耶穌基督",
    "上帝",
    "聖神",
    "阿們",
    "哈利路亞",
    "主日禮拜",
    "施洗約翰",
    "福音",
];

const COMPACT_MANDARIN_CHURCH_HOTWORDS: &[&str] = &[
    "耶穌基督",
    "聖靈",
    "阿們",
    "哈利路亞",
    "洗腳禮",
    "聖餐禮",
    "施洗約翰",
    "福音",
];

/// 熱詞數量與總字數上限（實測超過 15 詞會大幅提高 Qwen3-ASR 熱詞外洩機率）
const MAX_ASR_HOTWORD_COUNT: usize = 12;
const MAX_ASR_HOTWORD_CHARS: usize = 64;

/// 講道語音辨識常見確定性錯字／諧音修正（零延遲，Breeze 與 Qwen3 皆套用）
const SERMON_FIXED_TYPOS: &[(&str, &str)] = &[
    // 禱告、讚美與台灣口音平捲舌常見誤辨（限定安全複合詞，不影響「祖先／祖國／祖父」）
    ("阿門", "阿們"),
    ("耶蘇", "耶穌"),
    ("耶叔", "耶穌"),
    ("基都", "基督"),
    ("祖耶穌", "主耶穌"),
    ("祖的緣故", "主的緣故"),
    ("為了祖", "為了主"),
    ("感謝祖", "感謝主"),
    ("讚美祖", "讚美主"),
    ("求祖", "求主"),
    ("願祖", "願主"),
    ("在祖裡", "在主裡"),
    ("靠著祖", "靠著主"),
    ("順福丈夫", "順服丈夫"),
    ("順父丈夫", "順服丈夫"),
    ("順福自己", "順服自己"),
    ("順父自己", "順服自己"),
    ("基督代教會", "基督待教會"),
    ("恨物", "恨惡"),
    ("愛自己的生子", "愛自己的身子"),
    ("哈利路雅", "哈利路亞"),
    ("哈里路亞", "哈利路亞"),
    ("哈利魯亞", "哈利路亞"),
    ("耶和樺", "耶和華"),
    ("耶和滑", "耶和華"),
    ("以馬內力", "以馬內利"),
    ("以馬內莉", "以馬內利"),
    // 聖禮與教會聚會專詞（含實測錯誤：洗腳禮、洗腳、聖餐禮、安息日、新受洗同靈、靈恩佈道會）
    ("西卡類", "洗腳禮"),
    ("西郊旅", "洗腳禮"),
    ("洗角禮", "洗腳禮"),
    ("洗腳裡", "洗腳禮"),
    ("洗教禮", "洗腳禮"),
    ("藉由洗教", "藉由洗腳"),
    ("洗教來", "洗腳來"),
    ("盛餐禮", "聖餐禮"),
    ("聖參禮", "聖餐禮"),
    ("新秀學同齡", "新受洗同靈"),
    ("新受洗同齡", "新受洗同靈"),
    ("新受洗的同齡", "新受洗的同靈"),
    ("新秀雪同齡", "新受洗同靈"),
    ("受洗同齡", "受洗同靈"),
    ("受洗的同齡", "受洗的同靈"),
    ("新秀雪統領", "新受洗同靈"),
    ("新受洗統領", "新受洗同靈"),
    ("安惜日", "安息日"),
    ("安洗日", "安息日"),
    ("靈恩步道會", "靈恩佈道會"),
    ("林恩佈道會", "靈恩佈道會"),
    ("十一奉線", "十一奉獻"),
    ("什一奉線", "十一奉獻"),
    ("什一奉獻", "十一奉獻"),
    ("弟兄姐妹", "弟兄姊妹"),
    ("君尊濟世", "君尊祭司"),
    // 聖經人物、地名與稱謂（限定安全詞組，避免誤改日常詞彙）
    ("詩七約翰", "施洗約翰"),
    ("詩奇與漢", "施洗約翰"),
    ("施洗約漢", "施洗約翰"),
    ("私洗約翰", "施洗約翰"),
    ("十七歲約翰", "施洗約翰"),
    ("詩席約翰", "施洗約翰"),
    ("世襲約翰", "施洗約翰"),
    ("深正", "申初"),
    ("深震", "申初"),
    ("升正", "申初"),
    ("約有深圳", "約有申初"),
    ("約在深圳", "約在申初"),
    ("大約深圳", "大約申初"),
    ("西門比特", "西門彼得"),
    ("使徒比特", "使徒彼得"),
    ("像比特說", "像彼得說"),
    ("比特說的", "彼得說的"),
    ("比特回答", "彼得回答"),
    ("西比泰", "西庇太"),
    ("西必太", "西庇太"),
    ("西畢太", "西庇太"),
    ("阿世阿勝", "亞細亞"),
    ("亞西亞", "亞細亞"),
    ("雅細亞", "亞細亞"),
    ("神的高雅", "神的羔羊"),
    ("上帝的高雅", "上帝的羔羊"),
    ("神的膏羊", "神的羔羊"),
    ("高羊", "羔羊"),
    ("稱為蠟筆", "稱為拉比"),
    ("叫他蠟筆", "叫他拉比"),
    ("客西馬泥", "客西馬尼"),
    ("客希馬尼", "客西馬尼"),
    ("法利塞人", "法利賽人"),
    ("法力賽人", "法利賽人"),
    // 聖經書卷名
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

/// 產生供 `Qwen3-ASR` 使用的精簡逗號分隔熱詞字串：
/// - 嚴格限制詞數與總長度（<= 12 詞、<= 64 字元），避免 Qwen3-ASR 0.6B 將熱詞清單直接當字幕輸出
/// - 優先採用使用者明確填寫的「自訂教會專有名詞」與簡短經文詞條
/// - 若使用者未填任何詞彙才補上 8 個最精煉核心講道熱詞
pub fn build_asr_hotwords(settings: &SermonSettings) -> Option<String> {
    let custom = parse_terms(&settings.custom_terms);
    let context_terms = parse_terms(&settings.sermon_context);

    if !settings.profile.is_sermon_mode() && custom.is_empty() && context_terms.is_empty() {
        return None;
    }

    let mut merged: Vec<String> = Vec::with_capacity(MAX_ASR_HOTWORD_COUNT);
    let mut total_chars: usize = 0;

    fn push_hotword(merged: &mut Vec<String>, total_chars: &mut usize, term: &str) {
        let len = term.chars().count();
        if !(2..=12).contains(&len) {
            return;
        }
        if merged.len() >= MAX_ASR_HOTWORD_COUNT || *total_chars + len > MAX_ASR_HOTWORD_CHARS {
            return;
        }
        if !merged.iter().any(|x| x == term) {
            *total_chars += len;
            merged.push(term.to_string());
        }
    }

    for t in &custom {
        push_hotword(&mut merged, &mut total_chars, t);
    }
    for t in &context_terms {
        push_hotword(&mut merged, &mut total_chars, t);
    }

    // 只有當使用者沒有填足自訂詞彙時，才補上少量精煉核心熱詞（不塞入 60 卷聖經清單）
    if settings.profile.is_sermon_mode() && merged.len() < 8 {
        let fallback_core = match settings.profile {
            ChurchProfile::Presbyterian => COMPACT_PRESBYTERIAN_HOTWORDS,
            ChurchProfile::MandarinChurch => COMPACT_MANDARIN_CHURCH_HOTWORDS,
            ChurchProfile::General => &[],
        };
        for &word in fallback_core {
            if merged.len() >= 8 {
                break;
            }
            push_hotword(&mut merged, &mut total_chars, word);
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

    // 上下文安全校正：僅在福音書／講道語境出現時才修正易與日常詞混淆的 lobby → 拉比
    out = apply_contextual_church_corrections(&out);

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

fn apply_contextual_church_corrections(input: &str) -> String {
    let mut out = input.to_string();

    // 1) 在受洗／聖禮／教會語境下的「同齡」→「同靈」（避免誤改一般年齡討論）
    if out.contains("同齡") {
        const FELLOWSHIP_CUES: &[&str] = &[
            "受洗", "洗腳", "聖餐", "浸禮", "主內", "教會", "禱告", "祈禱", "安息日", "靈恩",
            "聚會", "傳道", "牧師",
        ];
        if FELLOWSHIP_CUES.iter().any(|cue| out.contains(cue)) {
            out = out.replace("同齡", "同靈");
        }
    }

    // 2) 講道模式下獨立出現的 Labi / labi（非英文常用詞）一律校正為「拉比」
    if out.to_ascii_lowercase().contains("labi") {
        out = replace_ascii_word_ignore_case(&out, "labi", "拉比");
    }

    // 3) 在福音書／講道語境下，將 Breeze/Whisper 誤辨的獨立 lobby/Lobby 校正為「拉比」
    if out.to_ascii_lowercase().contains("lobby") {
        const RABBI_CONTEXT_CUES: &[&str] = &[
            "耶穌", "約翰", "門徒", "夫子", "老師", "稱為", "稱呼", "叫做", "叫他", "叫祂",
            "住在哪", "在哪裡", "跟從", "跟隨", "翻出來", "意思", "問", "聖經", "經文", "福音",
            "安德烈", "彼得", "主", "神", "拉比", "猶太",
        ];
        if RABBI_CONTEXT_CUES.iter().any(|cue| out.contains(cue)) {
            out = replace_ascii_word_ignore_case(&out, "lobby", "拉比");
        }
    }

    out
}

fn replace_ascii_word_ignore_case(input: &str, needle: &str, replacement: &str) -> String {
    let n_bytes = needle.as_bytes();
    let n_len = n_bytes.len();
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + n_len <= bytes.len() && bytes[i..i + n_len].eq_ignore_ascii_case(n_bytes) {
            let prev_ascii = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
            let next_ascii = i + n_len < bytes.len() && bytes[i + n_len].is_ascii_alphanumeric();
            if !prev_ascii && !next_ascii {
                out.push_str(replacement);
                i += n_len;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// 產生精煉附加於內嵌翻譯 LLM 系統提示詞中的講道背景與宗派校正指示（保持精簡以維持低延遲）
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
                "長老教會台語講道：優先用上帝、聖神、主日禮拜、祈禱、兄姊、阿們。"
            } else {
                "長老教會講道：校正聖經專詞諧音，統一用上帝、聖神、主日禮拜、阿們；不可把洗腳改成洗禮或改寫原意。"
            };
            parts.push(extra.to_string());
        }
        ChurchProfile::MandarinChurch => {
            let extra = if target == TargetLanguage::Taigi {
                "基督教講道：校正聖經與教會專詞（耶穌基督、聖靈、恩典、禱告、阿們）。"
            } else {
                "基督教講道：依和合本校正人名地名與教會用語（神、聖靈、洗腳禮、聖餐禮、施洗約翰、彼得、拉比、申初、亞細亞、阿們）；不可把洗腳改洗禮或把申初改升天。"
            };
            parts.push(extra.to_string());
        }
        ChurchProfile::General => {}
    }

    if !ctx.is_empty() {
        parts.push(format!("本日經文／主題：{ctx}。"));
    }

    if !custom.is_empty() {
        parts.push(format!("優先專詞：{}。", custom.join("、")));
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
    fn corrects_true_jesus_church_and_bible_test_homophones() {
        let settings = SermonSettings {
            profile: ChurchProfile::MandarinChurch,
            sermon_context: String::new(),
            custom_terms: String::new(),
        };

        let fixed = apply_church_corrections(
            "今天安惜日講西卡類和盛餐禮，為新秀雪統領禱告，十七歲約翰見證神的高雅，西比泰的兒子與阿世阿勝七家教會。",
            &settings,
        );
        assert_eq!(
            fixed,
            "今天安息日講洗腳禮和聖餐禮，為新受洗同靈禱告，施洗約翰見證神的羔羊，西庇太的兒子與亞細亞七家教會。"
        );

        let fixed2 = apply_church_corrections(
            "那時約有深圳，門徒叫他Lobby，什麼叫做Labi，新受洗的同齡與新秀雪同齡，像比特說的我們有君尊濟世的身分，耶穌藉由洗教來教導我們。",
            &settings,
        );
        assert_eq!(
            fixed2,
            "那時約有申初，門徒叫他拉比，什麼叫做拉比，新受洗的同靈與新受洗同靈，像彼得說的我們有君尊祭司的身分，耶穌藉由洗腳來教導我們。"
        );

        let fixed3 = apply_church_corrections(
            "妻子順福丈夫是為了祖的緣故，沒有人恨物自己的身子，正像基督代教會一樣，感謝祖，紀念祖先。",
            &settings,
        );
        assert_eq!(
            fixed3,
            "妻子順服丈夫是為了主的緣故，沒有人恨惡自己的身子，正像基督待教會一樣，感謝主，紀念祖先。"
        );

        // 非福音語境的深圳、lobby、比特幣不應被誤改
        assert_eq!(
            apply_church_corrections("我在深圳飯店的 lobby 聊比特幣", &settings),
            "我在深圳飯店的 lobby 聊比特幣"
        );
    }

    #[test]
    fn leaves_general_mode_untouched() {
        let settings = SermonSettings::default();
        assert_eq!(
            apply_church_corrections("阿門 聖靈 創世紀 西卡類", &settings),
            "阿門 聖靈 創世紀 西卡類"
        );
        assert!(build_asr_hotwords(&settings).is_none());
    }

    #[test]
    fn builds_compact_prioritized_hotwords_without_bloating_prompt() {
        let settings = SermonSettings {
            profile: ChurchProfile::MandarinChurch,
            sermon_context: "羅馬書 8:1-17；靠聖靈得勝".to_string(),
            custom_terms: "林牧師、洗腳禮、聖餐禮".to_string(),
        };
        let hw = build_asr_hotwords(&settings).expect("hotwords should be generated");
        assert!(hw.starts_with("林牧師,洗腳禮,聖餐禮,"));
        let count = hw.split(',').count();
        assert!(count <= MAX_ASR_HOTWORD_COUNT, "too many hotwords: {count}");
        assert!(
            hw.chars().count() <= MAX_ASR_HOTWORD_CHARS + MAX_ASR_HOTWORD_COUNT,
            "hotwords string too long: {hw}"
        );
    }
}
