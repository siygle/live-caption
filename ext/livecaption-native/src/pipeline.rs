use crate::asr::EmbeddedAsrEngine;
use crate::audio::{
    AudioCaptureHandle, decode_media_file_to_16k_mono, list_input_devices, system_audio_supported,
};
use crate::church::{apply_church_corrections, build_asr_hotwords};
use crate::hardware::{detect_hardware, lower_current_thread_priority};
use crate::models::ModelManager;
use crate::qr::encode_qr_matrix;
use crate::server::{
    BroadcastEvent, CaptionBroadcastServer, generate_access_token, list_lan_interfaces,
};
use crate::translator::{EmbeddedTranslator, TranslatorSession, is_too_short_for_llm};
use crate::types::{
    AsrProfile, AudioDeviceInfo, CaptionEntry, ChurchProfile, ComputePreference, EngineSnapshot,
    HardwareReport, LatencyMode, ModelStatus, NetworkInterfaceInfo, QrMatrixPayload, ResourceMode,
    SermonSettings, TargetLanguage, TranslatorProfile,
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
    captions_version: AtomicU64,
    status_text: RwLock<String>,
    last_error: RwLock<Option<String>>,
    target_language: RwLock<TargetLanguage>,
    target_label: Arc<RwLock<String>>,
    asr_profile: RwLock<AsrProfile>,
    translator_profile: RwLock<TranslatorProfile>,
    compute_pref: RwLock<ComputePreference>,
    latency_mode: RwLock<LatencyMode>,
    resource_mode: RwLock<ResourceMode>,
    sermon_settings: RwLock<SermonSettings>,
    selected_device: RwLock<Option<String>>,
    selected_ip: RwLock<String>,
    access_token: Arc<RwLock<Option<String>>>,
    active_asr_provider: RwLock<String>,
    active_llm_backend: RwLock<String>,
    captions: Arc<RwLock<VecDeque<CaptionEntry>>>,
}

/// 傳遞給獨立 LLM 執行緒的第二階段校正與翻譯工作
struct LlmJob {
    id: u64,
    timestamp: String,
    original: String,
    target: TargetLanguage,
    sermon: SermonSettings,
    asr_provider: String,
    started: Instant,
}

/// 整個即時語音辨識、內嵌翻譯與 Wi-Fi 廣播系統的核心協調器
pub struct LivePipeline {
    runtime: Option<Runtime>,
    models: ModelManager,
    state: Arc<SharedState>,
    server: Arc<Mutex<Option<CaptionBroadcastServer>>>,
    audio_stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    worker_stop_flag: Arc<AtomicBool>,
}

impl LivePipeline {
    pub fn new() -> Self {
        // 區網 WebSocket 廣播與模型下載僅需 2 條非同步背景執行緒，避免多核機開滿閒置執行緒浪費記憶體
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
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
        let access_token = Arc::new(RwLock::new(Some(generate_access_token())));

        let default_asr = models.default_asr_profile();
        let default_translator = models.default_translator_profile();
        let state = Arc::new(SharedState {
            running: AtomicBool::new(false),
            speech_detected: AtomicBool::new(false),
            audio_rms_bits: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            next_caption_id: AtomicU64::new(1),
            captions_version: AtomicU64::new(1),
            status_text: RwLock::new("待命中（掃描右側 QR Code 即可先開啟觀眾端畫面）".to_string()),
            last_error: RwLock::new(None),
            target_language: RwLock::new(TargetLanguage::Mandarin),
            target_label: target_label.clone(),
            asr_profile: RwLock::new(default_asr),
            translator_profile: RwLock::new(default_translator),
            compute_pref: RwLock::new(ComputePreference::Auto),
            latency_mode: RwLock::new(LatencyMode::LowLatency),
            resource_mode: RwLock::new(ResourceMode::Friendly),
            sermon_settings: RwLock::new(SermonSettings::default()),
            selected_device: RwLock::new(default_device),
            selected_ip: RwLock::new(default_ip),
            access_token: access_token.clone(),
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
            access_token,
        ) {
            Ok(srv) => Some(srv),
            Err(err) => {
                *state.last_error.write() = Some(format!("字幕伺服器啟動失敗：{err}"));
                None
            }
        };

        Self {
            runtime: Some(runtime),
            models,
            state,
            server: Arc::new(Mutex::new(server)),
            audio_stop_tx: Mutex::new(None),
            worker_stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    fn runtime_handle(&self) -> tokio::runtime::Handle {
        self.runtime
            .as_ref()
            .expect("LivePipeline runtime active")
            .handle()
            .clone()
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
        self.runtime_handle().spawn(async move {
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

    pub fn set_latency_mode(&self, code: &str) {
        *self.state.latency_mode.write() = LatencyMode::from_code(code);
    }

    pub fn set_resource_mode(&self, code: &str) {
        *self.state.resource_mode.write() = ResourceMode::from_code(code);
    }

    pub fn set_church_profile(&self, code: &str) {
        self.state.sermon_settings.write().profile = ChurchProfile::from_code(code);
    }

    pub fn set_sermon_context(&self, text: String) {
        self.state.sermon_settings.write().sermon_context = text.trim().to_string();
    }

    pub fn set_custom_terms(&self, text: String) {
        self.state.sermon_settings.write().custom_terms = text.trim().to_string();
    }

    pub fn set_token_required(&self, enabled: bool) {
        let mut guard = self.state.access_token.write();
        if enabled {
            if guard.is_none() {
                *guard = Some(generate_access_token());
            }
        } else {
            *guard = None;
        }
    }

    pub fn rotate_access_token(&self) {
        *self.state.access_token.write() = Some(generate_access_token());
    }

    pub fn restart_server(&self, port: u16) -> Result<()> {
        let mut guard = self.server.lock();
        if let Some(mut old) = guard.take() {
            old.stop();
        }
        let srv = CaptionBroadcastServer::start(
            &self.runtime_handle(),
            port,
            self.state.captions.clone(),
            self.state.target_label.clone(),
            self.state.access_token.clone(),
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
        let token = self.state.access_token.read().clone();
        match token {
            Some(tok) => format!("http://{ip}:{port}/?token={tok}"),
            None => format!("http://{ip}:{port}"),
        }
    }

    pub fn qr_matrix(&self) -> Result<QrMatrixPayload> {
        encode_qr_matrix(&self.join_url())
    }

    /// 開始即時收音、辨識、翻譯與字幕廣播（ASR 與 LLM 雙執行緒並行 + 兩階段漸進推送）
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

        // 透過 unbounded channel 將推論完成（含草稿與完稿）字幕即時回傳至非同步廣播任務
        let (caption_tx, mut caption_rx) = mpsc::unbounded_channel::<CaptionEntry>();

        let state_for_broadcaster = state.clone();
        let server_for_broadcaster = self.server.clone();
        self.runtime_handle().spawn(async move {
            while let Some(entry) = caption_rx.recv().await {
                let srv_guard = server_for_broadcaster.lock();
                upsert_and_broadcast(&state_for_broadcaster, srv_guard.as_ref(), entry);
            }
        });

        // 獨立的 LLM 校正／翻譯執行緒（常駐 LlamaContext + KV-Cache；上限 3 筆佇列防純 CPU 積壓延遲雪崩）
        let (llm_tx, llm_rx) = std::sync::mpsc::sync_channel::<LlmJob>(3);
        let llm_models = models.clone();
        let llm_state = state.clone();
        let llm_caption_tx = caption_tx.clone();
        std::thread::Builder::new()
            .name("livecaption-llm".to_string())
            .spawn(move || {
                run_llm_worker(llm_rx, llm_models, llm_state, llm_caption_tx);
            })?;

        // 獨立的 VAD + ASR 辨識執行緒（出字立刻推送第一階段草稿，並排程給 LLM 執行緒並行校正）
        let state_for_worker = state.clone();
        std::thread::Builder::new()
            .name("livecaption-asr".to_string())
            .spawn(move || {
                let resource_mode = *state_for_worker.resource_mode.read();
                if resource_mode == ResourceMode::Friendly {
                    lower_current_thread_priority();
                }

                let pref = *state_for_worker.compute_pref.read();
                let profile = *state_for_worker.asr_profile.read();
                let latency_mode = *state_for_worker.latency_mode.read();
                let sermon_init = state_for_worker.sermon_settings.read().clone();
                let init_hotwords = build_asr_hotwords(&sermon_init);

                let mut segmenter = SpeechSegmenter::new(&models.silero_vad_path(), latency_mode);

                let mut asr = match EmbeddedAsrEngine::load(
                    &models,
                    profile,
                    pref,
                    resource_mode,
                    init_hotwords,
                ) {
                    Ok(engine) => {
                        *state_for_worker.active_asr_provider.write() =
                            engine.active_provider().to_string();
                        Some(engine)
                    }
                    Err(err) => {
                        *state_for_worker.last_error.write() = Some(err.to_string());
                        *state_for_worker.status_text.write() = format!(
                            "收音監測中（{}）· 尚未載入 ASR 模型",
                            segmenter.backend_name()
                        );
                        None
                    }
                };

                if asr.is_some() {
                    *state_for_worker.status_text.write() = format!(
                        "即時收音辨識中（{} · {}）",
                        resolved_device,
                        segmenter.backend_name()
                    );
                }

                while !stop_flag.load(Ordering::Relaxed) {
                    // 支援執途中即時切換 VAD 切句模式（低延遲 <-> 長句精準）
                    let desired_latency = *state_for_worker.latency_mode.read();
                    if segmenter.mode() != desired_latency {
                        segmenter =
                            SpeechSegmenter::new(&models.silero_vad_path(), desired_latency);
                        if asr.is_some() {
                            *state_for_worker.status_text.write() = format!(
                                "即時收音辨識中（{} · {}）",
                                resolved_device,
                                segmenter.backend_name()
                            );
                        }
                    }

                    // 若使用 Qwen3-ASR 且講道熱詞變更，於靜默空檔自動刷新熱詞設定
                    refresh_asr_hotwords_if_needed(&mut asr, &models, &state_for_worker);

                    match audio_rx.blocking_recv() {
                        Some(samples) => {
                            let (speech, segments) = segmenter.push(&samples);
                            state_for_worker
                                .speech_detected
                                .store(speech, Ordering::Relaxed);

                            for seg in segments {
                                dispatch_asr_segment(
                                    &seg,
                                    asr.as_ref(),
                                    &state_for_worker,
                                    &caption_tx,
                                    &llm_tx,
                                    false,
                                );
                            }
                        }
                        None => break,
                    }
                }

                // 停止前沖出最後一句
                for seg in segmenter.flush() {
                    dispatch_asr_segment(
                        &seg,
                        asr.as_ref(),
                        &state_for_worker,
                        &caption_tx,
                        &llm_tx,
                        false,
                    );
                }

                // 結束前關閉 llm_tx，讓 LLM 執行緒把最後一句完稿處理完再平滑結束
                drop(llm_tx);

                state_for_worker
                    .speech_detected
                    .store(false, Ordering::Relaxed);
                state_for_worker
                    .audio_rms_bits
                    .store(0.0f32.to_bits(), Ordering::Relaxed);
            })?;

        Ok(())
    }

    /// 匯入本機影片或音訊檔（.mp4 / .mov / .mp3 / .m4a / .wav）直接送入雙執行緒即時管線測試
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
        self.runtime_handle().spawn(async move {
            while let Some(entry) = caption_rx.recv().await {
                let srv_guard = server_for_broadcaster.lock();
                upsert_and_broadcast(&state_for_broadcaster, srv_guard.as_ref(), entry);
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

                let resource_mode = *state.resource_mode.read();
                if resource_mode == ResourceMode::Friendly {
                    lower_current_thread_priority();
                }

                let pref = *state.compute_pref.read();
                let profile = *state.asr_profile.read();
                let latency_mode = *state.latency_mode.read();
                let sermon_init = state.sermon_settings.read().clone();
                let init_hotwords = build_asr_hotwords(&sermon_init);

                let mut segmenter = SpeechSegmenter::new(&models.silero_vad_path(), latency_mode);

                let asr = match EmbeddedAsrEngine::load(
                    &models,
                    profile,
                    pref,
                    resource_mode,
                    init_hotwords,
                ) {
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

                // 檔案測試同樣啟用獨立 LLM 並行執行緒＋兩階段漸進推送
                // 佇列容量設為 2：維持 ASR／LLM 並行重疊，同時避免高速 Qwen3-ASR 搶先堆積大量未翻譯段、
                // 搶走純 CPU 算力而拉高每句定稿等待延遲（Issue #10）
                let (llm_tx, llm_rx) = std::sync::mpsc::sync_channel::<LlmJob>(2);
                let llm_models = models.clone();
                let llm_state = state.clone();
                let llm_caption_tx = caption_tx.clone();
                let llm_handle = std::thread::Builder::new()
                    .name("livecaption-file-llm".to_string())
                    .spawn(move || {
                        run_llm_worker(llm_rx, llm_models, llm_state, llm_caption_tx);
                    })
                    .ok();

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
                    *state.status_text.write() =
                        format!("正在辨識測試檔案：{file_name}（{pct}%）");

                    let (speech, segments) = segmenter.push(chunk);
                    state.speech_detected.store(speech, Ordering::Relaxed);

                    for seg in segments {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        dispatch_asr_segment(&seg, Some(&asr), &state, &caption_tx, &llm_tx, true);
                    }
                }

                if !stop_flag.load(Ordering::Relaxed) {
                    for seg in segmenter.flush() {
                        dispatch_asr_segment(&seg, Some(&asr), &state, &caption_tx, &llm_tx, true);
                    }
                }

                drop(llm_tx);
                if let Some(handle) = llm_handle {
                    let _ = handle.join();
                }

                if !stop_flag.load(Ordering::Relaxed) {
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
        self.state.captions_version.fetch_add(1, Ordering::Relaxed);
        if let Some(srv) = self.server.lock().as_ref() {
            srv.broadcast(&BroadcastEvent::Clear);
        }
    }

    /// 推送一筆測試字幕（可於下載模型前先驗證手機掃 QR Code 與即時同步效果）
    pub fn push_test_caption(&self, original: &str, translated: &str) -> CaptionEntry {
        let target = *self.state.target_language.read();
        let sermon = self.state.sermon_settings.read().clone();
        let entry = CaptionEntry {
            id: self.state.next_caption_id.fetch_add(1, Ordering::Relaxed),
            timestamp: Local::now().format("%H:%M:%S").to_string(),
            original: original.to_string(),
            translated: apply_church_corrections(translated, &sermon),
            target_language: target.code().to_string(),
            target_label: target.label().to_string(),
            latency_ms: 0,
            backend_note: "測試推播".to_string(),
            is_final: true,
        };
        upsert_and_broadcast(&self.state, self.server.lock().as_ref(), entry.clone());
        entry
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        self.snapshot_since(None)
    }

    /// 增量快照：當 `last_captions_version` 等於目前字幕版本號時省略完整字幕陣列序列化（降 99% 輪詢開銷）
    pub fn snapshot_since(&self, last_captions_version: Option<u64>) -> EngineSnapshot {
        let srv_guard = self.server.lock();
        let (server_running, server_port, audience_count) = match srv_guard.as_ref() {
            Some(s) => (s.is_running(), s.port(), s.audience_count()),
            None => (false, DEFAULT_PORT, 0),
        };
        let selected_ip = self.state.selected_ip.read().clone();
        let token_opt = self.state.access_token.read().clone();
        let token_required = token_opt.is_some();
        let join_url = match token_opt {
            Some(tok) => format!("http://{selected_ip}:{server_port}/?token={tok}"),
            None => format!("http://{selected_ip}:{server_port}"),
        };
        let target = *self.state.target_language.read();
        let asr_profile = *self.state.asr_profile.read();
        let translator_profile = *self.state.translator_profile.read();
        let latency_mode = *self.state.latency_mode.read();
        let resource_mode = *self.state.resource_mode.read();
        let sermon = self.state.sermon_settings.read().clone();
        let asr_ready = self.models.is_asr_installed(asr_profile);
        let translator_ready = self.models.find_translator_gguf(translator_profile).is_some();
        let captions_version = self.state.captions_version.load(Ordering::Relaxed);
        let captions_unchanged = last_captions_version == Some(captions_version);
        let captions: Vec<CaptionEntry> = if captions_unchanged {
            Vec::new()
        } else {
            self.state.captions.read().iter().cloned().collect()
        };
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
            system_audio_supported: system_audio_supported(),
            selected_device: self.state.selected_device.read().clone(),
            audio_level: f32::from_bits(self.state.audio_rms_bits.load(Ordering::Relaxed)),
            speech_detected: self.state.speech_detected.load(Ordering::Relaxed),
            server_running,
            server_port,
            selected_ip,
            join_url,
            token_required,
            audience_count,
            active_asr_provider: self.state.active_asr_provider.read().clone(),
            active_llm_backend: self.state.active_llm_backend.read().clone(),
            latency_mode: latency_mode.code().to_string(),
            latency_label: latency_mode.label().to_string(),
            resource_mode: resource_mode.code().to_string(),
            resource_label: resource_mode.label().to_string(),
            church_profile: sermon.profile.code().to_string(),
            church_label: sermon.profile.label().to_string(),
            sermon_context: sermon.sermon_context,
            custom_terms: sermon.custom_terms,
            models_dir: self.models.root_dir().to_string_lossy().into_owned(),
            captions_version,
            captions_unchanged,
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
        // 使用 shutdown_background 避免在非同步／測試上下文結束時 drop Runtime 發生 panic
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_background();
        }
    }
}

/// 依字幕 ID 原地更新（支援兩階段草稿 → 完稿替換）或新增並即時廣播至所有觀眾手機
fn upsert_and_broadcast(
    state: &SharedState,
    server: Option<&CaptionBroadcastServer>,
    entry: CaptionEntry,
) {
    {
        let mut guard = state.captions.write();
        if let Some(existing) = guard.iter_mut().rev().find(|c| c.id == entry.id) {
            *existing = entry.clone();
        } else {
            if guard.len() >= MAX_HISTORY {
                guard.pop_front();
            }
            guard.push_back(entry.clone());
        }
    }
    state.captions_version.fetch_add(1, Ordering::Relaxed);
    if let Some(srv) = server {
        srv.broadcast(&BroadcastEvent::Caption { entry });
    }
}

fn refresh_asr_hotwords_if_needed(
    asr: &mut Option<EmbeddedAsrEngine>,
    models: &ModelManager,
    state: &SharedState,
) {
    let Some(engine) = asr.as_ref() else {
        return;
    };
    if !engine.supports_hotwords() {
        return;
    }
    let desired_hw = build_asr_hotwords(&state.sermon_settings.read());
    if engine.hotwords() == desired_hw.as_deref() {
        return;
    }
    let profile = engine.profile();
    let pref = *state.compute_pref.read();
    let resource_mode = *state.resource_mode.read();
    if let Ok(reloaded) = EmbeddedAsrEngine::load(models, profile, pref, resource_mode, desired_hw)
    {
        *state.active_asr_provider.write() = reloaded.active_provider().to_string();
        *asr = Some(reloaded);
    }
}

/// 第一階段（ASR 執行緒）：完成辨識後立刻送出草稿字幕，並將校正翻譯任務交給獨立 LLM 執行緒
fn dispatch_asr_segment(
    seg: &[f32],
    asr: Option<&EmbeddedAsrEngine>,
    state: &SharedState,
    caption_tx: &mpsc::UnboundedSender<CaptionEntry>,
    llm_tx: &std::sync::mpsc::SyncSender<LlmJob>,
    allow_backpressure: bool,
) {
    let Some(asr_engine) = asr else {
        return;
    };

    let started = Instant::now();
    let raw_text = match asr_engine.transcribe(seg) {
        Ok(t) if !t.trim().is_empty() => t,
        Ok(_) => return,
        Err(err) => {
            *state.last_error.write() = Some(format!("語音辨識失敗：{err}"));
            return;
        }
    };

    let target = *state.target_language.read();
    let sermon = state.sermon_settings.read().clone();
    let corrected_asr = apply_church_corrections(&raw_text, &sermon);
    let asr_ms = started.elapsed().as_millis() as u64;
    let id = state.next_caption_id.fetch_add(1, Ordering::Relaxed);
    let timestamp = Local::now().format("%H:%M:%S").to_string();
    let asr_provider = asr_engine.active_provider().to_string();

    if target == TargetLanguage::Passthrough || is_too_short_for_llm(&corrected_asr) {
        let entry = CaptionEntry {
            id,
            timestamp,
            original: corrected_asr.clone(),
            translated: corrected_asr,
            target_language: target.code().to_string(),
            target_label: target.label().to_string(),
            latency_ms: asr_ms,
            backend_note: format!("ASR: {asr_provider}"),
            is_final: true,
        };
        let _ = caption_tx.send(entry);
        return;
    }

    // 階段 1：立刻推播 ASR 初稿（讓現場觀眾與主控台免等 LLM 就先看到文字）
    let draft_entry = CaptionEntry {
        id,
        timestamp: timestamp.clone(),
        original: corrected_asr.clone(),
        translated: corrected_asr.clone(),
        target_language: target.code().to_string(),
        target_label: target.label().to_string(),
        latency_ms: asr_ms,
        backend_note: format!("即時初稿（校正翻譯中…）· {asr_provider}"),
        is_final: false,
    };
    let _ = caption_tx.send(draft_entry);

    // 階段 2：送入背景 LLM 執行緒並行處理
    // - 即時收音（allow_backpressure = false）：採用非阻塞 try_send，純 CPU 滿載時不積壓長佇列、立刻回退為校正原語
    // - 離線檔案測試（allow_backpressure = true）：使用阻塞 send 確保每一句都完整翻譯
    let job = LlmJob {
        id,
        timestamp: timestamp.clone(),
        original: corrected_asr.clone(),
        target,
        sermon,
        asr_provider: asr_provider.clone(),
        started,
    };
    let send_failed = if allow_backpressure {
        llm_tx.send(job).is_err()
    } else {
        llm_tx.try_send(job).is_err()
    };
    if send_failed {
        let fallback_entry = CaptionEntry {
            id,
            timestamp,
            original: corrected_asr.clone(),
            translated: corrected_asr,
            target_language: target.code().to_string(),
            target_label: target.label().to_string(),
            latency_ms: asr_ms,
            backend_note: format!("ASR: {asr_provider}（翻譯忙碌，已校正原語直出）"),
            is_final: true,
        };
        let _ = caption_tx.send(fallback_entry);
    }
}

/// 獨立 LLM 執行緒：常駐 `LlamaContext` 並重用 System Prompt KV-Cache，完成後原地更新字幕
fn run_llm_worker(
    llm_rx: std::sync::mpsc::Receiver<LlmJob>,
    models: ModelManager,
    state: Arc<SharedState>,
    caption_tx: mpsc::UnboundedSender<CaptionEntry>,
) {
    if *state.resource_mode.read() == ResourceMode::Friendly {
        lower_current_thread_priority();
    }

    let mut loaded: Option<(TranslatorProfile, ComputePreference, EmbeddedTranslator)> = None;

    // 若一開始就非純辨識模式，先預載翻譯模型（避免第一句額外花時間載入 GGUF）；
    // 若為純辨識模式，絕不載入翻譯模型，以節省記憶體（Issue #7）。
    if *state.target_language.read() != TargetLanguage::Passthrough {
        let pref = *state.compute_pref.read();
        let tr_profile = *state.translator_profile.read();
        match EmbeddedTranslator::load(&models, tr_profile, pref) {
            Ok(tr) => {
                *state.active_llm_backend.write() = tr.active_backend().to_string();
                loaded = Some((tr_profile, pref, tr));
            }
            Err(err) => {
                *state.active_llm_backend.write() = "未載入（將原語直出）".to_string();
                if state.last_error.read().is_none() {
                    *state.last_error.write() = Some(err.to_string());
                }
            }
        }
    } else {
        *state.active_llm_backend.write() = "純辨識模式（已跳過翻譯模型）".to_string();
    }

    let mut pending_job: Option<LlmJob> = None;

    loop {
        let first_job = match pending_job.take() {
            Some(j) => j,
            None => match llm_rx.recv() {
                Ok(j) => j,
                Err(_) => break,
            },
        };

        // 雙重防護：若目前目標語言或該筆工作已切為純辨識，絕不載入翻譯模型，並主動釋放已載入模型記憶體
        if first_job.target == TargetLanguage::Passthrough
            || *state.target_language.read() == TargetLanguage::Passthrough
        {
            if loaded.take().is_some() {
                *state.active_llm_backend.write() = "純辨識模式（已釋放翻譯模型）".to_string();
            }
            let note = format!("ASR: {}", first_job.asr_provider);
            let _ = caption_tx.send(finalize_fallback(first_job, note));
            continue;
        }

        let pref = *state.compute_pref.read();
        let tr_profile = *state.translator_profile.read();

        let need_reload = match &loaded {
            Some((prof, cp, _)) => *prof != tr_profile || *cp != pref,
            None => true,
        };

        if need_reload {
            match EmbeddedTranslator::load(&models, tr_profile, pref) {
                Ok(tr) => {
                    *state.active_llm_backend.write() = tr.active_backend().to_string();
                    loaded = Some((tr_profile, pref, tr));
                }
                Err(err) => {
                    *state.active_llm_backend.write() = "未載入（將原語直出）".to_string();
                    if state.last_error.read().is_none() {
                        *state.last_error.write() = Some(err.to_string());
                    }
                    let note = format!("ASR: {}（未安裝翻譯模型）", first_job.asr_provider);
                    let _ = caption_tx.send(finalize_fallback(first_job, note));
                    continue;
                }
            }
        }

        let (_, _, translator) = loaded.as_ref().expect("translator just loaded");
        let session_resource_mode = *state.resource_mode.read();
        let mut session = match translator.start_session(session_resource_mode) {
            Ok(s) => s,
            Err(err) => {
                *state.last_error.write() = Some(format!("翻譯工作階段初始化失敗：{err}"));
                let _ = caption_tx.send(finalize_fallback(
                    first_job,
                    "翻譯初始化異常（原語回退）".to_string(),
                ));
                continue;
            }
        };

        let mut current = Some(first_job);
        while let Some(job) = current.take() {
            if job.target == TargetLanguage::Passthrough
                || *state.target_language.read() == TargetLanguage::Passthrough
            {
                let note = format!("ASR: {}", job.asr_provider);
                let _ = caption_tx.send(finalize_fallback(job, note));
                // 離開內部 session 以釋放已載入的翻譯模型記憶體
                break;
            }

            let now_pref = *state.compute_pref.read();
            let now_prof = *state.translator_profile.read();
            let now_res = *state.resource_mode.read();
            if now_prof != tr_profile || now_pref != pref || now_res != session_resource_mode {
                pending_job = Some(job);
                break;
            }

            run_single_llm_job(job, &mut session, &state, &caption_tx);

            match llm_rx.recv() {
                Ok(next) => current = Some(next),
                Err(_) => return,
            }
        }

        // 先釋放借用 translator 的 session，再於切換純辨識模式時立即卸載 GGUF 模型記憶體
        drop(session);
        if *state.target_language.read() == TargetLanguage::Passthrough && loaded.take().is_some() {
            *state.active_llm_backend.write() = "純辨識模式（已釋放翻譯模型）".to_string();
        }
    }
}

fn run_single_llm_job(
    job: LlmJob,
    session: &mut TranslatorSession<'_>,
    state: &SharedState,
    caption_tx: &mpsc::UnboundedSender<CaptionEntry>,
) {
    let (translated, backend_note) = match session.translate(&job.original, job.target, &job.sermon)
    {
        Ok(out) => {
            let sermon_tag = if job.sermon.profile.is_sermon_mode() {
                " · 講道校正"
            } else {
                ""
            };
            (
                out,
                format!(
                    "{} + {}{sermon_tag}",
                    job.asr_provider,
                    session.active_backend()
                ),
            )
        }
        Err(err) => {
            *state.last_error.write() = Some(format!("即時翻譯錯誤（已回退原語）：{err}"));
            (job.original.clone(), "翻譯異常（原語回退）".to_string())
        }
    };

    let entry = CaptionEntry {
        id: job.id,
        timestamp: job.timestamp,
        original: job.original,
        translated,
        target_language: job.target.code().to_string(),
        target_label: job.target.label().to_string(),
        latency_ms: job.started.elapsed().as_millis() as u64,
        backend_note,
        is_final: true,
    };
    let _ = caption_tx.send(entry);
}

fn finalize_fallback(job: LlmJob, note: String) -> CaptionEntry {
    CaptionEntry {
        id: job.id,
        timestamp: job.timestamp,
        original: job.original.clone(),
        translated: job.original,
        target_language: job.target.code().to_string(),
        target_label: job.target.label().to_string(),
        latency_ms: job.started.elapsed().as_millis() as u64,
        backend_note: note,
        is_final: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn e2e_local_pipeline_server_and_sermon_wav() {
        let t0 = Instant::now();
        let pipe = LivePipeline::new();
        println!("LivePipeline::new() took {:?}", t0.elapsed());

        let snap = pipe.snapshot();
        println!(
            "server_running={}, port={}, token_required={}, join_url={}, last_error={:?}",
            snap.server_running, snap.server_port, snap.token_required, snap.join_url, snap.last_error
        );
        assert!(snap.server_running, "server should be running: {:?}", snap.last_error);
        assert!(snap.token_required);
        assert!(snap.join_url.contains("?token="));

        // 1) 驗證無權杖 HTTP 請求被擋（403）且含安全標頭，帶權杖則 200 回傳 viewer.html
        let port = snap.server_port;
        let rt_handle = pipe.runtime_handle();
        let token_query = snap.join_url.split_once('?').map(|(_, q)| q.to_string()).unwrap();
        let (s_unauth, h_nosniff, h_csp, s_auth, body_auth) = rt_handle.block_on(async move {
            let client = reqwest::Client::new();
            let r1 = client
                .get(format!("http://127.0.0.1:{port}/api/state"))
                .send()
                .await
                .unwrap();
            let s1 = r1.status().as_u16();
            let nosniff = r1
                .headers()
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let csp = r1
                .headers()
                .get("content-security-policy")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();

            let r2 = client
                .get(format!("http://127.0.0.1:{port}/?{token_query}"))
                .send()
                .await
                .unwrap();
            let s2 = r2.status().as_u16();
            let body2 = r2.text().await.unwrap();
            (s1, nosniff, csp, s2, body2)
        });
        println!("Unauth /api/state -> HTTP {s_unauth}, nosniff={h_nosniff}, csp_present={}", !h_csp.is_empty());
        println!("Auth /?token=...  -> HTTP {s_auth}, viewer_html_len={}", body_auth.len());
        assert_eq!(s_unauth, 403);
        assert_eq!(h_nosniff, "nosniff");
        assert!(!h_csp.is_empty());
        assert_eq!(s_auth, 200);
        assert!(body_auth.contains("即時語音翻譯字幕"));

        // 2) 驗證本機講道音檔端對端辨識＋講道校正＋Metal LLM 翻譯
        if let Ok(wav_path) = std::env::var("LIVECAPTION_E2E_WAV") {
            pipe.set_asr_profile("qwen3_asr_06b");
            pipe.set_translator_profile("qwen1.5b");
            pipe.set_target_language("mandarin");
            pipe.set_church_profile("mandarin_church");
            pipe.set_sermon_context("羅馬書 8:1-17".to_string());
            pipe.set_custom_terms("洗腳禮,聖餐禮,阿們".to_string());

            let t_start = Instant::now();
            pipe.analyze_media_file(wav_path).expect("analyze_media_file failed");
            for _ in 0..120 {
                std::thread::sleep(std::time::Duration::from_millis(250));
                let s = pipe.snapshot();
                if !s.running {
                    break;
                }
            }
            let final_snap = pipe.snapshot();
            println!(
                "E2E audio done in {:?}: status={}, err={:?}, captions={}",
                t_start.elapsed(),
                final_snap.status_text,
                final_snap.last_error,
                final_snap.captions.len()
            );
            for c in &final_snap.captions {
                println!(
                    "  [id={} final={} {}ms] orig={} | trans={} | note={}",
                    c.id, c.is_final, c.latency_ms, c.original, c.translated, c.backend_note
                );
            }
            assert!(!final_snap.captions.is_empty(), "expected at least one caption from sermon wav");
            assert!(final_snap.captions.iter().all(|c| c.is_final));
        }
    }
}
