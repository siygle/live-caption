use crate::types::AudioDeviceInfo;
use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tokio::sync::mpsc;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
pub const SYSTEM_AUDIO_DEVICE_ID: &str = "__system_audio__";
pub const SYSTEM_AUDIO_DEVICE_NAME: &str = "電腦系統音訊（Chrome / YouTube 影片迴路）";

/// 判斷目前作業系統環境是否支援「電腦系統音訊迴路」（macOS Process Tap / Windows WASAPI / Linux PipeWire·PulseAudio）
pub fn system_audio_supported() -> bool {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        true
    }
    #[cfg(target_os = "linux")]
    {
        linux_loopback::is_available()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        false
    }
}

/// 列舉系統上所有可用的外部／內建音訊輸入裝置，並在支援迴路擷取的平台上置頂「電腦系統音訊迴路」
pub fn list_input_devices() -> Vec<AudioDeviceInfo> {
    let mut out = Vec::new();

    if system_audio_supported() {
        out.push(AudioDeviceInfo {
            id: SYSTEM_AUDIO_DEVICE_ID.to_string(),
            name: SYSTEM_AUDIO_DEVICE_NAME.to_string(),
            is_default: false,
            sample_rate: 48_000,
            channels: 1,
        });
    }

    #[cfg(target_os = "macos")]
    let mut physical = macos_tap_ffi::list_input_devices_fast();

    #[cfg(not(target_os = "macos"))]
    let mut physical = {
        let host = cpal::default_host();
        let default_name = host
            .default_input_device()
            .and_then(|d| d.name().ok())
            .unwrap_or_default();
        let mut list = Vec::new();
        if let Ok(devices) = host.input_devices() {
            for (idx, device) in devices.enumerate() {
                let name = device
                    .name()
                    .unwrap_or_else(|_| format!("Input Device #{}", idx + 1));
                let is_default = !default_name.is_empty() && name == default_name;
                let (sample_rate, channels) = device
                    .default_input_config()
                    .map(|c| (c.sample_rate().0, c.channels()))
                    .unwrap_or((48_000, 1));

                list.push(AudioDeviceInfo {
                    id: name.clone(),
                    name,
                    is_default,
                    sample_rate,
                    channels,
                });
            }
        }
        list
    };

    physical.sort_by(|a, b| b.is_default.cmp(&a.is_default).then_with(|| a.name.cmp(&b.name)));
    out.extend(physical);
    out
}

/// 持有正在執行中的音訊擷取串流（支援 cpal 外部音源、Windows WASAPI Loopback、macOS CoreAudio Process Tap 與 Linux PipeWire/PulseAudio Monitor）
#[allow(dead_code)]
pub enum AudioCaptureHandle {
    Cpal(Stream),
    #[cfg(target_os = "macos")]
    MacOsTap(MacOsSystemTap),
    #[cfg(target_os = "linux")]
    LinuxLoopback(linux_loopback::LinuxSystemLoopback),
}

impl AudioCaptureHandle {
    pub fn start(
        device_id_or_name: Option<&str>,
        audio_tx: mpsc::Sender<Vec<f32>>,
        rms_bits: Arc<AtomicU32>,
    ) -> Result<(Self, String)> {
        let is_system_audio = matches!(
            device_id_or_name,
            Some(SYSTEM_AUDIO_DEVICE_ID) | Some(SYSTEM_AUDIO_DEVICE_NAME)
        );

        if is_system_audio {
            #[cfg(target_os = "macos")]
            {
                let tap = MacOsSystemTap::start(audio_tx, rms_bits)?;
                return Ok((Self::MacOsTap(tap), SYSTEM_AUDIO_DEVICE_NAME.to_string()));
            }

            #[cfg(target_os = "windows")]
            {
                return start_windows_loopback(audio_tx, rms_bits);
            }

            #[cfg(target_os = "linux")]
            {
                let loopback = linux_loopback::LinuxSystemLoopback::start(audio_tx, rms_bits)?;
                return Ok((
                    Self::LinuxLoopback(loopback),
                    SYSTEM_AUDIO_DEVICE_NAME.to_string(),
                ));
            }

            #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
            {
                return Err(anyhow!("此作業系統暫不支援系統音訊迴路，請改選實體或虛擬輸入裝置。"));
            }
        }

        let host = cpal::default_host();
        let device = match device_id_or_name {
            Some(target) if !target.trim().is_empty() => host
                .devices()
                .context("無法列舉音訊裝置")?
                .find(|d| d.name().ok().as_deref() == Some(target))
                .ok_or_else(|| anyhow!("找不到指定的音訊輸入裝置：{target}"))?,
            _ => host
                .default_input_device()
                .ok_or_else(|| anyhow!("系統中沒有可用的音訊輸入裝置"))?,
        };

        let resolved_name = device
            .name()
            .unwrap_or_else(|_| "Default Input".to_string());
        let supported = device
            .default_input_config()
            .context("無法讀取音訊輸入裝置設定")?;

        let stream = build_cpal_input_stream(&device, supported, audio_tx, rms_bits)?;
        Ok((Self::Cpal(stream), resolved_name))
    }
}

#[cfg(target_os = "windows")]
fn start_windows_loopback(
    audio_tx: mpsc::Sender<Vec<f32>>,
    rms_bits: Arc<AtomicU32>,
) -> Result<(AudioCaptureHandle, String)> {
    let host = cpal::default_host();
    let output_dev = host
        .default_output_device()
        .ok_or_else(|| anyhow!("找不到 Windows 預設音訊輸出裝置，無法啟用 WASAPI Loopback。"))?;
    let supported = output_dev
        .default_output_config()
        .context("無法讀取 Windows 輸出裝置設定（WASAPI Loopback）")?;
    let stream = build_cpal_input_stream(&output_dev, supported, audio_tx, rms_bits)?;
    Ok((
        AudioCaptureHandle::Cpal(stream),
        SYSTEM_AUDIO_DEVICE_NAME.to_string(),
    ))
}

fn build_cpal_input_stream(
    device: &cpal::Device,
    supported: cpal::SupportedStreamConfig,
    audio_tx: mpsc::Sender<Vec<f32>>,
    rms_bits: Arc<AtomicU32>,
) -> Result<Stream> {
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();
    let in_rate = config.sample_rate.0;
    let channels = config.channels.max(1) as usize;

    let err_fn = |err| {
        tracing::error!("Audio capture stream error: {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let mut resampler = LinearResampler::new(in_rate, TARGET_SAMPLE_RATE);
            device.build_input_stream(
                &config,
                move |data: &[f32], _| {
                    push_interleaved(
                        data.iter().copied(),
                        channels,
                        &mut resampler,
                        &audio_tx,
                        &rms_bits,
                    );
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::I16 => {
            let mut resampler = LinearResampler::new(in_rate, TARGET_SAMPLE_RATE);
            device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    push_interleaved(
                        data.iter().map(|&s| s as f32 / i16::MAX as f32),
                        channels,
                        &mut resampler,
                        &audio_tx,
                        &rms_bits,
                    );
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::U16 => {
            let mut resampler = LinearResampler::new(in_rate, TARGET_SAMPLE_RATE);
            device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    push_interleaved(
                        data.iter().map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0),
                        channels,
                        &mut resampler,
                        &audio_tx,
                        &rms_bits,
                    );
                },
                err_fn,
                None,
            )?
        }
        other => {
            return Err(anyhow!("不支援的音源取樣格式：{other:?}"));
        }
    };

    stream.play().context("啟動外部音源擷取失敗")?;
    Ok(stream)
}

#[cfg(target_os = "macos")]
mod macos_tap_ffi {
    use super::*;
    use std::ffi::{CStr, c_char, c_void};

    type LcAudioCallback = extern "C" fn(*const f32, u32, u32, *mut c_void);
    type LcDeviceVisitor = extern "C" fn(*const c_char, u32, u16, u8, *mut c_void);

    unsafe extern "C" {
        fn lc_macos_tap_start(
            callback: LcAudioCallback,
            user_data: *mut c_void,
            out_sample_rate: *mut u32,
            out_status: *mut i32,
        ) -> *mut c_void;
        fn lc_macos_tap_stop(handle: *mut c_void);
        fn lc_macos_list_input_devices(visitor: LcDeviceVisitor, user_data: *mut c_void);
    }

    extern "C" fn on_device_visited(
        name: *const c_char,
        sample_rate: u32,
        channels: u16,
        is_default: u8,
        user_data: *mut c_void,
    ) {
        if name.is_null() || user_data.is_null() {
            return;
        }
        let Ok(name_str) = unsafe { CStr::from_ptr(name) }.to_str() else {
            return;
        };
        let list = unsafe { &mut *(user_data as *mut Vec<AudioDeviceInfo>) };
        list.push(AudioDeviceInfo {
            id: name_str.to_string(),
            name: name_str.to_string(),
            is_default: is_default != 0,
            sample_rate,
            channels,
        });
    }

    pub fn list_input_devices_fast() -> Vec<AudioDeviceInfo> {
        let mut list = Vec::new();
        unsafe {
            lc_macos_list_input_devices(
                on_device_visited,
                (&mut list as *mut Vec<AudioDeviceInfo>) as *mut c_void,
            );
        }
        list
    }

    struct TapContext {
        resampler: LinearResampler,
        tx: mpsc::Sender<Vec<f32>>,
        rms_bits: Arc<AtomicU32>,
    }

    extern "C" fn on_tap_audio(
        samples: *const f32,
        frame_count: u32,
        channels: u32,
        user_data: *mut c_void,
    ) {
        if samples.is_null() || user_data.is_null() || frame_count == 0 {
            return;
        }
        let ch = channels.max(1) as usize;
        let total = frame_count as usize * ch;
        let slice = unsafe { std::slice::from_raw_parts(samples, total) };
        let ctx = unsafe { &mut *(user_data as *mut TapContext) };
        push_interleaved(
            slice.iter().copied(),
            ch,
            &mut ctx.resampler,
            &ctx.tx,
            &ctx.rms_bits,
        );
    }

    pub struct MacOsSystemTap {
        raw_handle: *mut c_void,
        ctx_ptr: *mut TapContext,
    }

    impl MacOsSystemTap {
        pub fn start(
            audio_tx: mpsc::Sender<Vec<f32>>,
            rms_bits: Arc<AtomicU32>,
        ) -> Result<Self> {
            let ctx = Box::new(TapContext {
                resampler: LinearResampler::new(48_000, TARGET_SAMPLE_RATE),
                tx: audio_tx,
                rms_bits,
            });
            let ctx_ptr = Box::into_raw(ctx);

            let mut actual_rate: u32 = 48_000;
            let mut status: i32 = 0;
            let raw_handle = unsafe {
                lc_macos_tap_start(
                    on_tap_audio,
                    ctx_ptr as *mut c_void,
                    &mut actual_rate,
                    &mut status,
                )
            };

            if raw_handle.is_null() {
                unsafe { drop(Box::from_raw(ctx_ptr)) };
                return Err(anyhow!(
                    "啟動 macOS 系統音訊擷取失敗（CoreAudio 狀態碼 {status}）。請到「系統設定 → 隱私權與安全性 → 螢幕與系統音訊錄製」開啟 LiveCaption 的「僅系統音訊錄製」權限後重試。"
                ));
            }

            if actual_rate != 48_000 && actual_rate > 0 {
                unsafe {
                    (*ctx_ptr).resampler = LinearResampler::new(actual_rate, TARGET_SAMPLE_RATE);
                }
            }

            Ok(Self {
                raw_handle,
                ctx_ptr,
            })
        }
    }

    impl Drop for MacOsSystemTap {
        fn drop(&mut self) {
            unsafe {
                lc_macos_tap_stop(self.raw_handle);
                drop(Box::from_raw(self.ctx_ptr));
            }
        }
    }
}

#[cfg(target_os = "macos")]
use macos_tap_ffi::MacOsSystemTap;

/// Linux 系統音訊迴路擷取（支援 PipeWire `pipewire-pulse` / PulseAudio `parec` 與原生 `pw-record`）
#[cfg(target_os = "linux")]
mod linux_loopback {
    use super::*;
    use std::io::Read;
    use std::process::{Child, Stdio};
    use std::sync::atomic::AtomicBool;

    fn find_in_path(bin: &str) -> bool {
        let Some(paths) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&paths).any(|dir| dir.join(bin).is_file())
    }

    pub fn is_available() -> bool {
        find_in_path("parec") || find_in_path("pw-record")
    }

    fn resolve_default_monitor() -> String {
        if let Ok(out) = Command::new("pactl").arg("get-default-sink").output() {
            if out.status.success() {
                let sink = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !sink.is_empty() {
                    return format!("{sink}.monitor");
                }
            }
        }
        "@DEFAULT_MONITOR@".to_string()
    }

    pub struct LinuxSystemLoopback {
        child: Option<Child>,
        stop_flag: Arc<AtomicBool>,
    }

    impl LinuxSystemLoopback {
        pub fn start(
            audio_tx: mpsc::Sender<Vec<f32>>,
            rms_bits: Arc<AtomicU32>,
        ) -> Result<Self> {
            let mut child = if find_in_path("parec") {
                let monitor = resolve_default_monitor();
                Command::new("parec")
                    .args([
                        "--format=float32le",
                        "--rate=16000",
                        "--channels=1",
                        "--latency-msec=80",
                        "--device",
                        &monitor,
                    ])
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .context("無法啟動 Linux `parec` 擷取系統音訊迴路（請確認 PipeWire / PulseAudio 服務正常）")?
            } else if find_in_path("pw-record") {
                Command::new("pw-record")
                    .args([
                        "--format=f32",
                        "--rate=16000",
                        "--channels=1",
                        "-P",
                        "stream.capture.sink=true",
                        "-",
                    ])
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .context("無法啟動 Linux `pw-record` 擷取 PipeWire 系統音訊")?
            } else {
                return Err(anyhow!(
                    "此 Linux 環境未安裝 `parec`（pipewire-pulse / pulseaudio-utils）或 `pw-record`（pipewire-audio），無法擷取系統音訊迴路。"
                ));
            };

            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| anyhow!("無法開啟 Linux 系統音訊迴路串流管線"))?;

            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_reader = stop_flag.clone();

            std::thread::Builder::new()
                .name("livecaption-linux-loopback".to_string())
                .spawn(move || {
                    // 每次讀取 100ms（1600 samples * 4 bytes = 6400 bytes）
                    let mut buf = [0u8; 6400];
                    let mut leftover: Vec<u8> = Vec::with_capacity(16);

                    while !stop_reader.load(Ordering::Relaxed) {
                        match stdout.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                leftover.extend_from_slice(&buf[..n]);
                                let usable = (leftover.len() / 4) * 4;
                                if usable == 0 {
                                    continue;
                                }
                                let samples: Vec<f32> = leftover[..usable]
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                leftover.drain(..usable);

                                let energy: f32 = samples.iter().map(|v| v * v).sum::<f32>()
                                    / samples.len().max(1) as f32;
                                let rms = energy.sqrt().clamp(0.0, 1.0);
                                let display_level = (rms * 4.5).powf(0.75).clamp(0.0, 1.0);
                                rms_bits.store(display_level.to_bits(), Ordering::Relaxed);

                                let _ = audio_tx.try_send(samples);
                            }
                            Err(_) => break,
                        }
                    }
                })?;

            Ok(Self {
                child: Some(child),
                stop_flag,
            })
        }
    }

    impl Drop for LinuxSystemLoopback {
        fn drop(&mut self) {
            self.stop_flag.store(true, Ordering::Relaxed);
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// 將本機影片或音訊檔案（.mp4 / .mov / .mp3 / .m4a / .wav 等）轉成 16kHz 單聲道 f32 PCM 供即時管線測試
pub fn decode_media_file_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    if !path.is_file() {
        return Err(anyhow!("找不到檔案：{}", path.display()));
    }
    // 正規化為絕對路徑，避免以 `-` 開頭的特殊檔名被子進程誤判為命令列旗標
    let safe_path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let safe_path_str = safe_path.to_string_lossy().into_owned();

    // 1. 優先使用 ffmpeg（支援幾乎所有影片與音訊格式，且直接輸出 16kHz mono f32le）
    let ffmpeg_candidates = ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "ffmpeg"];
    for bin in ffmpeg_candidates {
        if let Ok(out) = Command::new(bin)
            .args([
                "-v",
                "error",
                "-i",
                &safe_path_str,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ])
            .output()
        {
            if out.status.success() && !out.stdout.is_empty() {
                let samples: Vec<f32> = out
                    .stdout
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                if !samples.is_empty() {
                    return Ok(samples);
                }
            }
        }
    }

    // 2. macOS 內建 afconvert 備援（免安裝 ffmpeg 也能解碼 .m4a / .mp3 / .wav / .aac）
    #[cfg(target_os = "macos")]
    {
        let mut nonce = [0u8; 8];
        let _ = getrandom::getrandom(&mut nonce);
        let nonce_hex: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
        let tmp_wav = std::env::temp_dir().join(format!(
            "livecaption_import_{}_{nonce_hex}.wav",
            std::process::id()
        ));
        let status = Command::new("/usr/bin/afconvert")
            .args([
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                &safe_path_str,
                &tmp_wav.to_string_lossy(),
            ])
            .status();
        let parsed = match status {
            Ok(s) if s.success() => read_pcm16_wav(&tmp_wav).ok(),
            _ => None,
        };
        let _ = std::fs::remove_file(&tmp_wav);
        if let Some(samples) = parsed {
            return Ok(samples);
        }
    }

    // 3. 純 Rust WAV 解析備援（適用 16-bit PCM WAV）
    if safe_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        return read_pcm16_wav(&safe_path);
    }

    Err(anyhow!(
        "無法解碼此影片／音訊格式，請確認系統已安裝 ffmpeg，或先轉為 16kHz WAV 檔再匯入。"
    ))
}

fn read_pcm16_wav(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(anyhow!("不是標準 RIFF/WAVE 音訊檔"));
    }
    let mut pos = 12usize;
    let mut sample_rate = 16_000u32;
    let mut channels = 1u16;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
        } else if id == b"data" {
            let mut mono = Vec::with_capacity(size / (2 * channels as usize));
            let frame_bytes = 2 * channels as usize;
            for frame in bytes[pos..pos + size].chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..channels as usize {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as f32
                        / i16::MAX as f32;
                    acc += s;
                }
                mono.push(acc / channels as f32);
            }
            let mut resampler = LinearResampler::new(sample_rate, TARGET_SAMPLE_RATE);
            return Ok(resampler.process(&mono));
        }
        pos += size + (size % 2);
    }
    Err(anyhow!("WAV 檔中找不到音訊資料區塊"))
}

fn push_interleaved<I: Iterator<Item = f32>>(
    samples: I,
    channels: usize,
    resampler: &mut LinearResampler,
    tx: &mpsc::Sender<Vec<f32>>,
    rms_bits: &Arc<AtomicU32>,
) {
    let mut mono = Vec::new();
    let mut acc = 0.0f32;
    let mut ch = 0usize;

    for s in samples {
        acc += s;
        ch += 1;
        if ch == channels {
            mono.push(acc / channels as f32);
            acc = 0.0;
            ch = 0;
        }
    }

    if mono.is_empty() {
        return;
    }

    let energy: f32 = mono.iter().map(|v| v * v).sum::<f32>() / mono.len() as f32;
    let rms = energy.sqrt().clamp(0.0, 1.0);
    let display_level = (rms * 4.5).powf(0.75).clamp(0.0, 1.0);
    rms_bits.store(display_level.to_bits(), Ordering::Relaxed);

    let resampled = resampler.process(&mono);
    if !resampled.is_empty() {
        let _ = tx.try_send(resampled);
    }
}

/// 輕量線性重取樣器：將 44.1kHz / 48kHz / 96kHz 外部錄音介面訊號即時轉為 16kHz 單聲道
pub struct LinearResampler {
    in_rate: u32,
    out_rate: u32,
    phase: f64,
    last_sample: f32,
    has_last: bool,
}

impl LinearResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate: in_rate.max(1),
            out_rate: out_rate.max(1),
            phase: 0.0,
            last_sample: 0.0,
            has_last: false,
        }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.in_rate == self.out_rate {
            return input.to_vec();
        }

        let step = self.in_rate as f64 / self.out_rate as f64;
        let expected = ((input.len() as f64) / step).ceil() as usize + 2;
        let mut out = Vec::with_capacity(expected);

        let mut prev = if self.has_last {
            self.last_sample
        } else {
            input[0]
        };

        while self.phase < input.len() as f64 {
            let idx = self.phase.floor() as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = if idx == 0 { prev } else { input[idx - 1] };
            let s1 = input[idx.min(input.len() - 1)];
            out.push(s0 + (s1 - s0) * frac);
            self.phase += step;
        }

        self.phase -= input.len() as f64;
        prev = *input.last().unwrap_or(&0.0);
        self.last_sample = prev;
        self.has_last = true;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_48khz_to_16khz() {
        let mut r = LinearResampler::new(48_000, 16_000);
        let input = vec![0.5f32; 4800];
        let out = r.process(&input);
        assert!((out.len() as i32 - 1600).abs() <= 2);
        assert!((out[100] - 0.5).abs() < 1e-4);
    }
}
