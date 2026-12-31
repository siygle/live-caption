use crate::types::LatencyMode;
use std::path::Path;

/// 語音端點偵測器：
/// - 優先載入 `silero_vad.onnx`（透過 `sherpa-onnx`）
/// - 若模型尚未下載或編譯未啟用 AI 引擎，自動退回穩定的自適應能量 VAD
/// - 支援「低延遲即時」與「長句精準」兩種切句參數
pub struct SpeechSegmenter {
    inner: VadBackend,
    mode: LatencyMode,
}

enum VadBackend {
    #[cfg(feature = "ai-engines")]
    Silero {
        vad: sherpa_onnx::VoiceActivityDetector,
        pending: Vec<f32>,
    },
    Energy(EnergyVad),
}

impl SpeechSegmenter {
    pub fn new(silero_model_path: &Path, mode: LatencyMode) -> Self {
        #[cfg(feature = "ai-engines")]
        {
            if silero_model_path.is_file() {
                if let Some(vad) = try_init_silero(silero_model_path, mode) {
                    tracing::info!(
                        "Silero VAD loaded ({}) from {}",
                        mode.code(),
                        silero_model_path.display()
                    );
                    return Self {
                        inner: VadBackend::Silero {
                            vad,
                            pending: Vec::with_capacity(2048),
                        },
                        mode,
                    };
                }
            }
        }

        let _ = silero_model_path;
        tracing::info!("Using built-in adaptive energy VAD ({})", mode.code());
        Self {
            inner: VadBackend::Energy(EnergyVad::with_mode(mode)),
            mode,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match (&self.inner, self.mode) {
            #[cfg(feature = "ai-engines")]
            (VadBackend::Silero { .. }, LatencyMode::LowLatency) => "Silero VAD · 低延遲",
            #[cfg(feature = "ai-engines")]
            (VadBackend::Silero { .. }, LatencyMode::Accurate) => "Silero VAD · 長句精準",
            (VadBackend::Energy(_), LatencyMode::LowLatency) => "Energy VAD · 低延遲",
            (VadBackend::Energy(_), LatencyMode::Accurate) => "Energy VAD · 長句精準",
        }
    }

    pub fn mode(&self) -> LatencyMode {
        self.mode
    }

    /// 餵入 16kHz 單聲道音訊，回傳 `(是否正在偵測到人聲, 切分完成的語句音訊片段清單)`
    pub fn push(&mut self, samples: &[f32]) -> (bool, Vec<Vec<f32>>) {
        match &mut self.inner {
            #[cfg(feature = "ai-engines")]
            VadBackend::Silero { vad, pending } => {
                pending.extend_from_slice(samples);
                const WINDOW: usize = 512;
                while pending.len() >= WINDOW {
                    let chunk: Vec<f32> = pending.drain(..WINDOW).collect();
                    vad.accept_waveform(&chunk);
                }
                let speech = vad.detected();
                let mut segments = Vec::new();
                while !vad.is_empty() {
                    if let Some(seg) = vad.front() {
                        let audio = seg.samples().to_vec();
                        if audio.len() >= 4_800 {
                            // 至少 0.3 秒才送 ASR，過濾短促爆音
                            segments.push(audio);
                        }
                        vad.pop();
                    } else {
                        break;
                    }
                }
                (speech, segments)
            }
            VadBackend::Energy(vad) => vad.push(samples),
        }
    }

    /// 停止收音時沖出殘留語句
    pub fn flush(&mut self) -> Vec<Vec<f32>> {
        match &mut self.inner {
            #[cfg(feature = "ai-engines")]
            VadBackend::Silero { vad, pending } => {
                pending.clear();
                vad.flush();
                let mut segments = Vec::new();
                while !vad.is_empty() {
                    if let Some(seg) = vad.front() {
                        let audio = seg.samples().to_vec();
                        if audio.len() >= 4_800 {
                            segments.push(audio);
                        }
                        vad.pop();
                    } else {
                        break;
                    }
                }
                segments
            }
            VadBackend::Energy(vad) => vad.flush(),
        }
    }
}

#[cfg(feature = "ai-engines")]
fn try_init_silero(path: &Path, mode: LatencyMode) -> Option<sherpa_onnx::VoiceActivityDetector> {
    let (min_silence, max_speech) = match mode {
        LatencyMode::LowLatency => (0.32, 5.0),
        LatencyMode::Accurate => (0.55, 10.0),
    };

    let mut cfg = sherpa_onnx::VadModelConfig::default();
    cfg.silero_vad.model = Some(path.to_string_lossy().into_owned());
    cfg.silero_vad.threshold = 0.48;
    cfg.silero_vad.min_silence_duration = min_silence;
    cfg.silero_vad.min_speech_duration = 0.22;
    cfg.silero_vad.max_speech_duration = max_speech;
    cfg.silero_vad.window_size = 512;
    cfg.sample_rate = 16_000;
    cfg.num_threads = 1;
    cfg.provider = Some("cpu".to_string());
    sherpa_onnx::VoiceActivityDetector::create(&cfg, 30.0)
}

/// 內建能量型 VAD（16kHz 單聲道），不依賴外部模型檔案
struct EnergyVad {
    in_speech: bool,
    buffer: Vec<f32>,
    silence_samples: usize,
    threshold: f32,
    min_speech_samples: usize,
    end_silence_samples: usize,
    max_segment_samples: usize,
}

impl EnergyVad {
    fn with_mode(mode: LatencyMode) -> Self {
        let (end_silence_samples, max_segment_samples) = match mode {
            LatencyMode::LowLatency => (16_000 * 35 / 100, 16_000 * 5),
            LatencyMode::Accurate => (16_000 * 60 / 100, 16_000 * 9),
        };
        Self {
            in_speech: false,
            buffer: Vec::with_capacity(max_segment_samples),
            silence_samples: 0,
            threshold: 0.018,
            min_speech_samples: 16_000 * 35 / 100, // 0.35 秒
            end_silence_samples,
            max_segment_samples,
        }
    }

    fn push(&mut self, samples: &[f32]) -> (bool, Vec<Vec<f32>>) {
        let mut segments = Vec::new();
        for chunk in samples.chunks(512) {
            let energy =
                (chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len().max(1) as f32).sqrt();
            let active = energy >= self.threshold;

            if active {
                self.in_speech = true;
                self.silence_samples = 0;
                self.buffer.extend_from_slice(chunk);
            } else if self.in_speech {
                self.buffer.extend_from_slice(chunk);
                self.silence_samples += chunk.len();
                if self.silence_samples >= self.end_silence_samples {
                    if self.buffer.len() >= self.min_speech_samples {
                        segments.push(std::mem::take(&mut self.buffer));
                    } else {
                        self.buffer.clear();
                    }
                    self.in_speech = false;
                    self.silence_samples = 0;
                }
            }

            if self.in_speech && self.buffer.len() >= self.max_segment_samples {
                segments.push(std::mem::take(&mut self.buffer));
                self.silence_samples = 0;
            }
        }
        (self.in_speech, segments)
    }

    fn flush(&mut self) -> Vec<Vec<f32>> {
        self.in_speech = false;
        self.silence_samples = 0;
        if self.buffer.len() >= self.min_speech_samples {
            vec![std::mem::take(&mut self.buffer)]
        } else {
            self.buffer.clear();
            Vec::new()
        }
    }
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::with_mode(LatencyMode::LowLatency)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_vad_segments_speech_followed_by_silence() {
        let mut vad = EnergyVad::with_mode(LatencyMode::LowLatency);
        let speech = vec![0.15f32; 16_000]; // 1 秒語音
        let silence = vec![0.0f32; 8_000]; // 0.5 秒靜音（超過 0.35s 門檻即切句）

        let (active, segs1) = vad.push(&speech);
        assert!(active);
        assert!(segs1.is_empty());

        let (active2, segs2) = vad.push(&silence);
        assert!(!active2);
        assert_eq!(segs2.len(), 1);
        assert!(segs2[0].len() >= 16_000);
    }

    #[test]
    fn low_latency_vad_splits_continuous_speech_at_five_seconds() {
        let mut vad = EnergyVad::with_mode(LatencyMode::LowLatency);
        let continuous = vec![0.2f32; 16_000 * 6]; // 連講 6 秒不換氣
        let (_active, segs) = vad.push(&continuous);
        assert_eq!(segs.len(), 1);
        assert!(segs[0].len() <= 16_000 * 5 + 512);
    }
}
