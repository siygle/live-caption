use crate::types::{ComputePreference, HardwareReport, ResourceMode};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use std::path::Path;

/// 依系統資源模式計算 ASR 與內嵌 LLM 的安全執行緒數：
/// - `Friendly`（預設）：至少預留 2 顆核心給作業系統與其他前景 App（PPT／OBS／Chrome），避免整機卡頓
/// - `MaxPerformance`：專機全速模式
pub fn compute_ai_threads(mode: ResourceMode) -> (i32, i32, i32) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    compute_ai_threads_for_cores(cores, mode)
}

/// 回傳 `(whisper_threads, qwen_asr_threads, llm_threads)`
pub fn compute_ai_threads_for_cores(cores: usize, mode: ResourceMode) -> (i32, i32, i32) {
    match mode {
        ResourceMode::Friendly => {
            let budget = cores.saturating_sub(2).max(2);
            let whisper = ((budget * 2) / 3).clamp(2, 6) as i32;
            let qwen_asr = (budget / 2).clamp(2, 4) as i32;
            let llm = (budget / 2).clamp(2, 4) as i32;
            (whisper, qwen_asr, llm)
        }
        ResourceMode::MaxPerformance => {
            let whisper = ((cores * 3) / 4).clamp(2, 8) as i32;
            let qwen_asr = (cores / 2).clamp(2, 6) as i32;
            let llm = (cores / 2).clamp(2, 8) as i32;
            (whisper, qwen_asr, llm)
        }
    }
}

/// 調降目前 AI 推論執行緒的作業系統排程優先權，讓前景簡報／OBS／瀏覽器永遠優先取得 CPU，
/// 系統閒置時仍可跑滿配額速度（零外部依賴，跨 Windows / macOS / Linux）。
pub fn lower_current_thread_priority() {
    #[cfg(target_os = "windows")]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(h_thread: *mut std::ffi::c_void, n_priority: i32) -> i32;
        }
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }

    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_UTILITY: u32 = 0x11;
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        }
    }

    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        const PRIO_PROCESS: i32 = 0;
        unsafe {
            // Linux 上 setpriority(PRIO_PROCESS, 0, +5) 僅調整呼叫執行緒（TID）的 nice 值，不影響 UI／收音執行緒
            let _ = setpriority(PRIO_PROCESS, 0, 5);
        }
    }
}

/// 自動偵測系統硬體環境（支援 Windows CUDA / Vulkan / DirectML / CPU 與 macOS Metal / CoreML / CPU）
pub fn detect_hardware(pref: ComputePreference) -> HardwareReport {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let detected_gpus = probe_gpus();
    let ai_engines_compiled = cfg!(feature = "ai-engines");

    if pref == ComputePreference::CpuOnly {
        return HardwareReport {
            os,
            arch,
            cpu_cores,
            detected_gpus,
            asr_provider: "cpu".to_string(),
            llm_backend: "cpu (forced)".to_string(),
            ai_engines_compiled,
        };
    }

    let asr_provider = pick_asr_provider(&detected_gpus);
    let llm_backend = pick_llm_backend(&detected_gpus);

    HardwareReport {
        os,
        arch,
        cpu_cores,
        detected_gpus,
        asr_provider,
        llm_backend,
        ai_engines_compiled,
    }
}

/// 依序回傳適合此平台的 sherpa-onnx provider 候選清單（自動嘗試並降級至 CPU）
pub fn asr_provider_candidates(pref: ComputePreference) -> Vec<&'static str> {
    if pref == ComputePreference::CpuOnly {
        return vec!["cpu"];
    }

    #[cfg(target_os = "windows")]
    {
        let mut list = Vec::new();
        if has_windows_cuda_runtime() {
            list.push("cuda");
        }
        if has_windows_directml_support() {
            list.push("directml");
        }
        list.push("cpu");
        list
    }

    #[cfg(target_os = "macos")]
    {
        // INT8 量化 Whisper ONNX 在 ONNX Runtime CPU 多執行緒（Apple Silicon NEON）比 CoreML EP 更穩定、不會出現空辨識
        vec!["cpu"]
    }

    #[cfg(target_os = "linux")]
    {
        let mut list = Vec::new();
        if Path::new("/dev/nvidia0").exists() {
            list.push("cuda");
        }
        list.push("cpu");
        list
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        vec!["cpu"]
    }
}

/// 判斷內嵌 llama-cpp-2 是否應優先嘗試 GPU offload（若失敗會在執行期自動降級 n_gpu_layers = 0）
pub fn should_try_llm_gpu(pref: ComputePreference) -> bool {
    if pref == ComputePreference::CpuOnly {
        return false;
    }

    #[cfg(target_os = "macos")]
    {
        true // Apple Silicon / macOS Metal
    }

    #[cfg(target_os = "windows")]
    {
        has_windows_vulkan_loader() || has_windows_cuda_runtime()
    }

    #[cfg(target_os = "linux")]
    {
        Path::new("/dev/nvidia0").exists() || Path::new("/dev/dri/renderD128").exists()
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        false
    }
}

fn pick_asr_provider(gpus: &[String]) -> String {
    #[cfg(target_os = "windows")]
    {
        if has_windows_cuda_runtime() {
            return "cuda (auto -> dml -> cpu)".to_string();
        }
        if has_windows_directml_support() && !gpus.is_empty() {
            return "directml (auto -> cpu)".to_string();
        }
        "cpu".to_string()
    }

    #[cfg(target_os = "macos")]
    {
        let _ = gpus;
        "cpu (Apple Silicon INT8 ONNX)".to_string()
    }

    #[cfg(target_os = "linux")]
    {
        if Path::new("/dev/nvidia0").exists() {
            return "cuda (auto -> cpu)".to_string();
        }
        let _ = gpus;
        "cpu".to_string()
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let _ = gpus;
        "cpu".to_string()
    }
}

fn pick_llm_backend(gpus: &[String]) -> String {
    #[cfg(target_os = "macos")]
    {
        let _ = gpus;
        "Metal (auto -> CPU fallback)".to_string()
    }

    #[cfg(target_os = "windows")]
    {
        if cfg!(feature = "cuda") && has_windows_cuda_runtime() {
            return "CUDA (auto -> CPU fallback)".to_string();
        }
        if has_windows_vulkan_loader() && !gpus.is_empty() {
            return "Vulkan (NVIDIA/AMD/Intel -> CPU fallback)".to_string();
        }
        "CPU".to_string()
    }

    #[cfg(target_os = "linux")]
    {
        if cfg!(feature = "cuda") && Path::new("/dev/nvidia0").exists() {
            return "CUDA (auto -> CPU fallback)".to_string();
        }
        if Path::new("/dev/dri/renderD128").exists() {
            return "Vulkan (auto -> CPU fallback)".to_string();
        }
        let _ = gpus;
        "CPU".to_string()
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let _ = gpus;
        "CPU".to_string()
    }
}

#[cfg(target_os = "windows")]
fn has_windows_cuda_runtime() -> bool {
    let sys32 = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
    Path::new(&format!("{sys32}\\System32\\nvcuda.dll")).exists()
}

#[cfg(target_os = "windows")]
fn has_windows_vulkan_loader() -> bool {
    let sys32 = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
    Path::new(&format!("{sys32}\\System32\\vulkan-1.dll")).exists()
}

#[cfg(target_os = "windows")]
fn has_windows_directml_support() -> bool {
    let sys32 = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
    Path::new(&format!("{sys32}\\System32\\dxgi.dll")).exists()
}

fn probe_gpus() -> Vec<String> {
    let mut gpus = Vec::new();

    #[cfg(target_os = "windows")]
    {
        if has_windows_cuda_runtime() {
            gpus.push("NVIDIA GPU (CUDA Driver detected)".to_string());
        }
        if has_windows_vulkan_loader() {
            gpus.push("Vulkan-capable GPU (NVIDIA / AMD / Intel)".to_string());
        }
        if has_windows_directml_support() {
            gpus.push("DirectX 12 / DirectML GPU".to_string());
        }
    }

    #[cfg(target_os = "macos")]
    {
        if std::env::consts::ARCH == "aarch64" {
            gpus.push("Apple Silicon GPU (Metal + CoreML)".to_string());
        } else {
            gpus.push("macOS GPU (Metal)".to_string());
        }
    }

    #[cfg(target_os = "linux")]
    {
        if Path::new("/dev/nvidia0").exists() {
            gpus.push("NVIDIA GPU (/dev/nvidia0)".to_string());
        }
        if Path::new("/dev/dri/renderD128").exists() {
            gpus.push("DRI / Vulkan GPU (/dev/dri/renderD128)".to_string());
        }
    }

    if gpus.is_empty() {
        gpus.push("無獨立 GPU（自動採用多執行緒 CPU 推論）".to_string());
    }

    gpus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_detection_returns_valid_report() {
        let report = detect_hardware(ComputePreference::Auto);
        assert!(report.cpu_cores >= 1);
        assert!(!report.asr_provider.is_empty());
        assert!(!report.llm_backend.is_empty());
    }

    #[test]
    fn cpu_only_preference_forces_cpu() {
        let report = detect_hardware(ComputePreference::CpuOnly);
        assert_eq!(report.asr_provider, "cpu");
        assert!(!should_try_llm_gpu(ComputePreference::CpuOnly));
    }

    #[test]
    fn friendly_resource_mode_reserves_cores_for_other_apps() {
        // 8 核機：友善模式下 Qwen3-ASR (3) + LLM (3) = 6 核，保留 2 核給 OBS/PPT/系統
        let (whisper_f, qwen_f, llm_f) = compute_ai_threads_for_cores(8, ResourceMode::Friendly);
        assert_eq!(whisper_f, 4);
        assert_eq!(qwen_f, 3);
        assert_eq!(llm_f, 3);
        assert!(qwen_f + llm_f <= 6);

        // 全速模式則開放較高併發
        let (whisper_m, qwen_m, llm_m) =
            compute_ai_threads_for_cores(8, ResourceMode::MaxPerformance);
        assert_eq!(whisper_m, 6);
        assert_eq!(qwen_m, 4);
        assert_eq!(llm_m, 4);
    }
}
