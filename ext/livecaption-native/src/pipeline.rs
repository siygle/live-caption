use crate::asr::EmbeddedAsrEngine;
use crate::audio::{AudioCaptureHandle, decode_media_file_to_16k_mono, list_input_devices};
use crate::hardware::detect_hardware;
use crate::models::ModelManager;
use crate::qr::encode_qr_matrix;
use crate::server::{BroadcastEvent, CaptionBroadcastServer, list_lan_interfaces};
use crate::translator::EmbeddedTranslator;
use crate::types::{
    AsrProfile, AudioDeviceInfo, CaptionEntry, ComputePreference, EngineSnapshot, HardwareReport,
    ModelStatus, NetworkInterfaceInfo, QrMatrixPayload, TargetLanguage, TranslatorProfile,
};
use crate::vad::SpeechSegmenter;
use anyhow::Result;
use chrono::Local;
use parking_lot::{Mutex, RwLock};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};

const DEFAULT_PORT: u16 = 8765;
const MAX_HISTORY: usize = 200;

struct SharedState {
    running: AtomicBool,
    speech_detected: AtomicBool,
    audio_rms_bits: Arc<AtomicU32>,
    next_caption_id: AtomicU64,
    status_text: RwLock<String>,
    last_error: RwLock<Option<String>>,
    target_language: RwLock<TargetLanguage>,
    target_label: Arc<RwLock<String>>,
    asr_profile: RwLock<AsrProfile>,
    translator_profile: RwLock<TranslatorProfile>,
    compute_pref: RwLock<ComputePreference>,
    selected_device: RwLock<Option<String>>,
    selected_ip: RwLock<String>,
    active_asr_provider: RwLock<String>,
    active_llm_backend: RwLock<String>,
    captions: Arc<RwLock<VecDeque<CaptionEntry>>>,
}

/// 整個即時語音辨識、內嵌翻譯與 Wi-Fi 廣播系統的核心協調器
pub struct LivePipeline {
    runtime: Runtime,
    models: ModelManager,
    state: Arc<SharedState>,
    server: Arc<Mutex<Option<CaptionBroadcastServer>>>,
    audio_stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    worker_stop_flag: Arc<AtomicBool>,
}

impl LivePipeline {
    pub fn new() -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("livecaption-rt")
            .build()
            .expect("failed to start tokio runtime");

        let models = ModelManager::new();
        let ifaces = list_lan_interfaces();
        let default_ip = ifaces
            .first()
            .map(|i| i.ip.clone())
            .unwrap_or_else(|| "127.0.0.1".to_string());

        let devices = list_input_devices();
        let default_device = devices.first().map(|d| d.name.clone());

        let hw = detect_hardware(ComputePreference::Auto);
        let target_label = Arc::new(RwLock::new(TargetLanguage::Mandarin.label().to_string()));
        let captions = Arc::new(RwLock::new(VecDeque::with_capacity(MAX_HISTORY)));

        let default_asr = models.default_asr_profile();
        let default_translator = models.default_translator_profile();
        let state = Arc::new(SharedState {
            running: AtomicBool::new(false),
            speech_detected: AtomicBool::new(false),
            audio_rms_bits: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            next_caption_id: AtomicU64::new(1),
            status_text: RwLock::new("待命中（掃描右側 QR Code 即可先開啟觀眾端畫面）".to_string()),
            last_error: RwLock::new(None),
            target_language: RwLock::new(TargetLanguage::Mandarin),
            target_label: target_label.clone(),
            asr_profile: RwLock::new(default_asr),
            translator_profile: RwLock::new(default_translator),
            compute_pref: RwLock::new(ComputePreference::Auto),
            selected_device: RwLock::new(default_device),
            selected_ip: RwLock::new(default_ip),
            active_asr_provider: RwLock::new(hw.asr_provider),
            active_llm_backend: RwLock::new(hw.llm_backend),
            captions: captions.clone(),
        });

        // 啟動 App 時即自動開啟區網字幕伺服器，讓現場觀眾可以先掃 QR Code 就位
        let server = match CaptionBroadcastServer::start(
            runtime.handle(),
            DEFAULT_PORT,
            captions,
            target_label,
        ) {
            Ok(srv) => Some(srv),
            Err(err) => {
                *state.last_error.write() = Some(format!("字幕伺服器啟動失敗：{err}"));
                None
            }
        };

        Self {
            runtime,
            models,
            state,
            server: Arc::new(Mutex::new(server)),
            audio_stop_tx: Mutex::new(None),
            worker_stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn hardware_report(&self) -> HardwareReport {
        detect_hardware(*self.state.compute_pref.read())
    }

    pub fn list_devices(&self) -> Vec<AudioDeviceInfo> {
        list_input_devices()
    }

    pub fn list_interfaces(&self) -> Vec<NetworkInterfaceInfo> {
        list_lan_interfaces()
    }

    pub fn list_models(&self) -> Vec<ModelStatus> {
        self.models.list_statuses()
    }

    pub fn download_model(&self, pack_id: String) {
        let models = self.models.clone();
        let state = self.state.clone();
        self.runtime.spawn(async move {
            *state.status_text.write() = format!("正在下載開源模型：{pack_id}…");
            *state.last_error.write() = None;
            match models.download_pack(&pack_id).await {
                Ok(()) => {
                    *state.status_text.write() = format!("模型 {pack_id} 下載完成！");
                }
                Err(err) => {
                    *state.last_error.write() = Some(format!("模型下載失敗 ({pack_id})：{err}"));
                    *state.status_text.write() = "模型下載發生錯誤".to_string();
                }
            }
        });
    }

    pub fn set_device(&self, device_name: String) {
        *self.state.selected_device.write() = if device_name.trim().is_empty() {
            None
        } else {
            Some(device_name)
        };
    }

    pub fn set_lan_ip(&self, ip: String) {
        if !ip.trim().is_empty() {
            *self.state.selected_ip.write() = ip.trim().to_string();
        }
    }

    pub fn set_target_language(&self, code: &str) {
        let target = TargetLanguage::from_code(code);
        *self.state.target_language.write() = target;
        *self.state.target_label.write() = target.label().to_string();
        if let Some(srv) = self.server.lock().as_ref() {
            srv.broadcast(&BroadcastEvent::TargetChanged {
                target_label: target.label().to_string(),
            });
        }
    }

    pub fn set_asr_profile(&self, code: &str) {
        *self.state.asr_profile.write() = AsrProfile::from_code(code);
    }

    pub fn set_translator_profile(&self, code: &str) {
        *self.state.translator_profile.write() = TranslatorProfile::from_code(code);
    }

    pub fn set_compute_preference(&self, code: &str) {
        let pref = ComputePreference::from_code(code);
        *self.state.compute_pref.write() = pref;
        let hw = detect_hardware(pref);
        *self.state.active_asr_provider.write() = hw.asr_provider;
        *self.state.active_llm_backend.write() = hw.llm_backend;
    }

    pub fn restart_server(&self, port: u16) -> Result<()> {
        let mut guard = self.server.lock();
        if let Some(mut old) = guard.take() {
            old.stop();
        }
        let srv = CaptionBroadcastServer::start(
            self.runtime.handle(),
            port,
            self.state.captions.clone(),
            self.state.target_label.clone(),
        )?;
        *guard = Some(srv);
        *self.state.last_error.write() = None;
        Ok(())
    }

    pub fn join_url(&self) -> String {
        let ip = self.state.selected_ip.read().clone();
        let port = self
            .server
            .lock()
            .as_ref()
            .map(|s| s.port())
            .unwrap_or(DEFAULT_PORT);
        format!("http://{ip}:{port}")
    }

    pub fn qr_matrix(&self) -> Result<QrMatrixPayload> {
        encode_qr_matrix(&self.join_url())
    }

    /// 開始即時收音、辨識、翻譯與字幕廣播
    pub fn start(&self) -> Result<()> {
        if self.state.running.load(Ordering::Relaxed) {
            return Ok(());
        }

        *self.state.last_error.write() = None;
        *self.state.status_text.write() = "正在初始化外部音源與本地開源模型…".to_string();

        let (audio_tx, mut audio_rx) = mpsc::channel::<Vec<f32>>(128);
        let (audio_stop_tx, audio_stop_rx) = oneshot::channel::<()>();
        let (audio_ready_tx, audio_ready_rx) = std::sync::mpsc::channel::<Result<String>>();

        let selected_device = self.state.selected_device.read().clone();
        let rms_bits = self.state.audio_rms_bits.clone();

        // 專屬音訊擷取執行緒（兼容 Windows WASAPI / macOS CoreAudio 的非 Send Stream）
        std::thread::Builder::new()
            .name("livecaption-audio".to_string())
            .spawn(move || {
                match AudioCaptureHandle::start(selected_device.as_deref(), audio_tx, rms_bits) {
                    Ok((_handle, resolved_name)) => {
                        let _ = audio_ready_tx.send(Ok(resolved_name));
                        let _ = audio_stop_rx.blocking_recv();
                    }
                    Err(err) => {
                        let _ = audio_ready_tx.send(Err(err));
                    }
                }
            })?;

        let resolved_device = audio_ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("音訊執行緒意外終止"))??;
        *self.state.selected_device.write() = Some(resolved_device.clone());
        *self.audio_stop_tx.lock() = Some(audio_stop_tx);

        self.worker_stop_flag.store(false, Ordering::Relaxed);
        self.state.running.store(true, Ordering::Relaxed);

        let state = self.state.clone();
        let models = self.models.clone();
        let stop_flag = self.worker_stop_flag.clone();

        // 透過 unbounded channel 將推論完成字幕即時回傳至非同步廣播任務
        let (caption_tx, mut caption_rx) = mpsc::unbounded_channel::<CaptionEntry>();

        let state_for_broadcaster = state.clone();
        let server_for_broadcaster = self.server.clone();
        self.runtime.spawn(async move {
            while let Some(entry) = caption_rx.recv().await {
                let srv_guard = server_for_broadcaster.lock();
                push_and_broadcast(&state_for_broadcaster, srv_guard.as_ref(), entry);
            }
        });

        // 啟動背景 AI 推論執行緒（載入本地 ASR + 內嵌翻譯 GGUF）
        let state_for_worker = state.clone();
        std::thread::Builder::new()
            .name("livecaption-ai".to_string())
            .spawn(move || {
                let pref = *state_for_worker.compute_pref.read();
                let profile = *state_for_worker.asr_profile.read();
                let mut segmenter = SpeechSegmenter::new(&models.silero_vad_path());

                let asr = match EmbeddedAsrEngine::load(&models, profile, pref) {
                    Ok(engine) => {
                        *state_for_worker.active_asr_provider.write() =
                            engine.active_provider().to_string();
                        Some(engine)
                    }
                    Err(err) => {
                        *state_for_worker.last_error.write() = Some(err.to_string());
                        *state_for_worker.status_text.write() =
                            format!("收音監測中（{}）· 尚未載入 ASR 模型", segmenter.backend_name());
                        None
                    }
                };

                let mut translator: Option<EmbeddedTranslator> = None;
                let target_now = *state_for_worker.target_language.read();
                let tr_profile = *state_for_worker.translator_profile.read();
                if target_now != TargetLanguage::Passthrough {
                    match EmbeddedTranslator::load(&models, tr_profile, pref) {
                        Ok(tr) => {
                            *state_for_worker.active_llm_backend.write() =
                                tr.active_backend().to_string();
                            translator = Some(tr);
                        }
                        Err(err) => {
                            *state_for_worker.active_llm_backend.write() =
                                "未載入（將原語直出）".to_string();
                            if state_for_worker.last_error.read().is_none() {
                                *state_for_worker.last_error.write() = Some(err.to_string());
                            }
                        }
                    }
                }

                if asr.is_some() {
                    *state_for_worker.status_text.write() = format!(
                        "即時收音辨識中（{} · {}）",
                        resolved_device,
                        segmenter.backend_name()
                    );
                }

                while !stop_flag.load(Ordering::Relaxed) {
                    match audio_rx.blocking_recv() {
                        Some(samples) => {
                            let (speech, segments) = segmenter.push(&samples);
                            state_for_worker
                                .speech_detected
                                .store(speech, Ordering::Relaxed);

                            for seg in segments {
                                process_segment(
                                    &seg,
                                    asr.as_ref(),
                                    &mut translator,
                                    &models,
                                    &state_for_worker,
                                    &caption_tx,
                                );
                            }
                        }
                        None => break,
                    }
                }

                // 停止前沖出最後一句
                for seg in segmenter.flush() {
                    process_segment(
                        &seg,
                        asr.as_ref(),
                        &mut translator,
                        &models,
                        &state_for_worker,
                        &caption_tx,
                    );
                }

                state_for_worker
                    .speech_detected
                    .store(false, Ordering::Relaxed);
                state_for_worker
                    .audio_rms_bits
                    .store(0.0f32.to_bits(), Ordering::Relaxed);
            })?;

        Ok(())
    }

    /// 匯入本機影片或音訊檔（.mp4 / .mov / .mp3 / .m4a / .wav）直接送入即時辨識＋翻譯管線測試
    pub fn analyze_media_file(&self, file_path: String) -> Result<()> {
        if self.state.running.load(Ordering::Relaxed) {
            self.stop();
        }

        let path = std::path::PathBuf::from(&file_path);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("媒體檔案")
            .to_string();

        *self.state.last_error.write() = None;
        *self.state.status_text.write() = format!("正在解碼檔案：{file_name}…");

        self.worker_stop_flag.store(false, Ordering::Relaxed);
        self.state.running.store(true, Ordering::Relaxed);

        let (caption_tx, mut caption_rx) = mpsc::unbounded_channel::<CaptionEntry>();
        let state_for_broadcaster = self.state.clone();
        let server_for_broadcaster = self.server.clone();
        self.runtime.spawn(async move {
            while let Some(entry) = caption_rx.recv().await {
                let srv_guard = server_for_broadcaster.lock();
                push_and_broadcast(&state_for_broadcaster, srv_guard.as_ref(), entry);
            }
        });

        let state = self.state.clone();
        let models = self.models.clone();
        let stop_flag = self.worker_stop_flag.clone();

        std::thread::Builder::new()
            .name("livecaption-file-test".to_string())
            .spawn(move || {
                let samples = match decode_media_file_to_16k_mono(&path) {
                    Ok(s) => s,
                    Err(err) => {
                        *state.last_error.write() = Some(err.to_string());
                        *state.status_text.write() = "檔案解碼失敗".to_string();
                        state.running.store(false, Ordering::Relaxed);
                        return;
                    }
                };

                let duration_sec = samples.len() as f32 / 16_000.0;
                *state.status_text.write() = format!(
                    "載入模型中，準備測試檔案：{file_name}（{duration_sec:.1} 秒）…"
                );

                let pref = *state.compute_pref.read();
                let profile = *state.asr_profile.read();
                let mut segmenter = SpeechSegmenter::new(&models.silero_vad_path());

                let asr = match EmbeddedAsrEngine::load(&models, profile, pref) {
                    Ok(engine) => {
                        *state.active_asr_provider.write() =
                            engine.active_provider().to_string();
                        engine
                    }
                    Err(err) => {
                        *state.last_error.write() = Some(err.to_string());
                        *state.status_text.write() = "尚未載入 ASR 模型，無法辨識檔案".to_string();
                        state.running.store(false, Ordering::Relaxed);
                        return;
                    }
                };

                let mut translator: Option<EmbeddedTranslator> = None;
                let tr_profile = *state.translator_profile.read();
                if *state.target_language.read() != TargetLanguage::Passthrough {
                    match EmbeddedTranslator::load(&models, tr_profile, pref) {
                        Ok(tr) => {
                            *state.active_llm_backend.write() = tr.active_backend().to_string();
                            translator = Some(tr);
                        }
                        Err(err) => {
                            *state.active_llm_backend.write() = "未載入（將原語直出）".to_string();
                            *state.last_error.write() = Some(err.to_string());
                        }
                    }
                }

                let total_chunks = samples.len().div_ceil(1600).max(1);
                for (idx, chunk) in samples.chunks(1600).enumerate() {
                    if stop_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let energy: f32 =
                        chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len().max(1) as f32;
                    let display_level = (energy.sqrt() * 4.5).powf(0.75).clamp(0.0, 1.0);
                    state
                        .audio_rms_bits
                        .store(display_level.to_bits(), Ordering::Relaxed);

                    let pct = ((idx + 1) * 100 / total_chunks).min(100);
                    *state.status_text.write() = format!(
                        "正在辨識測試檔案：{file_name}（{pct}%）"
                    );

                    let (speech, segments) = segmenter.push(chunk);
                    state.speech_detected.store(speech, Ordering::Relaxed);

                    for seg in segments {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        process_segment(
                            &seg,
                            Some(&asr),
                            &mut translator,
                            &models,
                            &state,
                            &caption_tx,
                        );
                    }
                }

                if !stop_flag.load(Ordering::Relaxed) {
                    for seg in segmenter.flush() {
                        process_segment(
                            &seg,
                            Some(&asr),
                            &mut translator,
                            &models,
                            &state,
                            &caption_tx,
                        );
                    }
                    *state.status_text.write() =
                        format!("檔案測試完成：{file_name}（共 {duration_sec:.1} 秒）");
                } else {
                    *state.status_text.write() = "已中止檔案測試".to_string();
                }

                state.running.store(false, Ordering::Relaxed);
                state.speech_detected.store(false, Ordering::Relaxed);
                state
                    .audio_rms_bits
                    .store(0.0f32.to_bits(), Ordering::Relaxed);
            })?;

        Ok(())
    }

    pub fn stop(&self) {
        self.worker_stop_flag.store(true, Ordering::Relaxed);
        if let Some(tx) = self.audio_stop_tx.lock().take() {
            let _ = tx.send(());
        }
        self.state.running.store(false, Ordering::Relaxed);
        self.state.speech_detected.store(false, Ordering::Relaxed);
        self.state
            .audio_rms_bits
            .store(0.0f32.to_bits(), Ordering::Relaxed);
        *self.state.status_text.write() = "已停止收音（觀眾字幕頁仍保持連線）".to_string();
    }

    pub fn clear_captions(&self) {
        self.state.captions.write().clear();
        if let Some(srv) = self.server.lock().as_ref() {
            srv.broadcast(&BroadcastEvent::Clear);
        }
    }

    /// 推送一筆測試字幕（可於下載模型前先驗證手機掃 QR Code 與即時同步效果）
    pub fn push_test_caption(&self, original: &str, translated: &str) -> CaptionEntry {
        let target = *self.state.target_language.read();
        let entry = CaptionEntry {
            id: self.state.next_caption_id.fetch_add(1, Ordering::Relaxed),
            timestamp: Local::now().format("%H:%M:%S").to_string(),
            original: original.to_string(),
            translated: translated.to_string(),
            target_language: target.code().to_string(),
            target_label: target.label().to_string(),
            latency_ms: 0,
            backend_note: "測試推播".to_string(),
        };
        push_and_broadcast(&self.state, self.server.lock().as_ref(), entry.clone());
        entry
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        let srv_guard = self.server.lock();
        let (server_running, server_port, audience_count) = match srv_guard.as_ref() {
            Some(s) => (s.is_running(), s.port(), s.audience_count()),
            None => (false, DEFAULT_PORT, 0),
        };
        let selected_ip = self.state.selected_ip.read().clone();
        let join_url = format!("http://{selected_ip}:{server_port}");
        let target = *self.state.target_language.read();
        let asr_profile = *self.state.asr_profile.read();
        let translator_profile = *self.state.translator_profile.read();
        let asr_ready = self.models.is_asr_installed(asr_profile);
        let translator_ready = self.models.find_translator_gguf(translator_profile).is_some();
        let captions: Vec<CaptionEntry> = self.state.captions.read().iter().cloned().collect();
        let total = self
            .state
            .next_caption_id
            .load(Ordering::Relaxed)
            .saturating_sub(1);

        EngineSnapshot {
            running: self.state.running.load(Ordering::Relaxed),
            status_text: self.state.status_text.read().clone(),
            last_error: self.state.last_error.read().clone(),
            target_language: target.code().to_string(),
            target_label: target.label().to_string(),
            asr_profile: asr_profile.code().to_string(),
            asr_label: asr_profile.label().to_string(),
            translator_profile: translator_profile.code().to_string(),
            translator_label: translator_profile.label().to_string(),
            asr_ready,
            translator_ready,
            selected_device: self.state.selected_device.read().clone(),
            audio_level: f32::from_bits(self.state.audio_rms_bits.load(Ordering::Relaxed)),
            speech_detected: self.state.speech_detected.load(Ordering::Relaxed),
            server_running,
            server_port,
            selected_ip,
            join_url,
            audience_count,
            active_asr_provider: self.state.active_asr_provider.read().clone(),
            active_llm_backend: self.state.active_llm_backend.read().clone(),
            models_dir: self.models.root_dir().to_string_lossy().into_owned(),
            captions,
            total_captions: total,
        }
    }
}

impl Drop for LivePipeline {
    fn drop(&mut self) {
        self.stop();
        if let Some(mut srv) = self.server.lock().take() {
            srv.stop();
        }
    }
}

fn push_and_broadcast(
    state: &SharedState,
    server: Option<&CaptionBroadcastServer>,
    entry: CaptionEntry,
) {
    {
        let mut guard = state.captions.write();
        if guard.len() >= MAX_HISTORY {
            guard.pop_front();
        }
        guard.push_back(entry.clone());
    }
    if let Some(srv) = server {
        srv.broadcast(&BroadcastEvent::Caption { entry });
    }
}

fn process_segment(
    seg: &[f32],
    asr: Option<&EmbeddedAsrEngine>,
    translator: &mut Option<EmbeddedTranslator>,
    models: &ModelManager,
    state: &SharedState,
    caption_tx: &mpsc::UnboundedSender<CaptionEntry>,
) {
    let Some(asr_engine) = asr else {
        return;
    };

    let started = Instant::now();
    let original = match asr_engine.transcribe(seg) {
        Ok(t) if !t.trim().is_empty() => t,
        Ok(_) => return,
        Err(err) => {
            *state.last_error.write() = Some(format!("語音辨識失敗：{err}"));
            return;
        }
    };

    let target = *state.target_language.read();
    let pref = *state.compute_pref.read();
    let tr_profile = *state.translator_profile.read();

    // 若使用者執行途中從「純辨識」切換到翻譯模式，按需載入內嵌 GGUF 翻譯模型
    if target != TargetLanguage::Passthrough && translator.is_none() {
        if let Ok(tr) = EmbeddedTranslator::load(models, tr_profile, pref) {
            *state.active_llm_backend.write() = tr.active_backend().to_string();
            *translator = Some(tr);
        }
    }

    let (translated, backend_note) = if target == TargetLanguage::Passthrough {
        (original.clone(), format!("ASR: {}", asr_engine.active_provider()))
    } else if let Some(tr) = translator.as_mut() {
        match tr.translate(&original, target) {
            Ok(out) => (
                out,
                format!("{} + {}", asr_engine.active_provider(), tr.active_backend()),
            ),
            Err(err) => {
                *state.last_error.write() = Some(format!("即時翻譯錯誤（已回退原語）：{err}"));
                (original.clone(), "翻譯異常（原語回退）".to_string())
            }
        }
    } else {
        (
            original.clone(),
            format!("ASR: {}（未安裝翻譯模型）", asr_engine.active_provider()),
        )
    };

    let entry = CaptionEntry {
        id: state.next_caption_id.fetch_add(1, Ordering::Relaxed),
        timestamp: Local::now().format("%H:%M:%S").to_string(),
        original,
        translated,
        target_language: target.code().to_string(),
        target_label: target.label().to_string(),
        latency_ms: started.elapsed().as_millis() as u64,
        backend_note,
    };

    let _ = caption_tx.send(entry);
}
