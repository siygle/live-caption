export type TargetLanguageCode = "mandarin" | "taigi" | "passthrough";
export type AsrProfileCode = "breeze26" | "qwen3_asr_06b" | "qwen3_asr_17b" | "breeze25";
export type TranslatorProfileCode = "qwen3b" | "qwen1.5b";
export type ComputePreferenceCode = "auto" | "cpu";
export type LatencyModeCode = "low_latency" | "accurate";
export type ResourceModeCode = "friendly" | "max_performance";
export type ChurchProfileCode = "general" | "presbyterian" | "mandarin_church";

export interface CaptionEntry {
  id: number;
  timestamp: string;
  original: string;
  translated: string;
  target_language: string;
  target_label: string;
  latency_ms: number;
  backend_note: string;
  is_final?: boolean;
}

export interface AudioDeviceInfo {
  id: string;
  name: string;
  is_default: boolean;
  sample_rate: number;
  channels: number;
}

export interface NetworkInterfaceInfo {
  name: string;
  ip: string;
  recommended: boolean;
}

export interface HardwareReport {
  os: string;
  arch: string;
  cpu_cores: number;
  detected_gpus: string[];
  asr_provider: string;
  llm_backend: string;
  ai_engines_compiled: boolean;
}

export interface ModelStatus {
  id: string;
  name: string;
  category: string;
  description: string;
  installed: boolean;
  size_hint: string;
  download_progress: number;
  downloading: boolean;
  missing_files: string[];
}

export interface QrMatrixPayload {
  text: string;
  size: number;
  modules: number[];
}

export interface EngineSnapshot {
  running: boolean;
  status_text: string;
  last_error: string | null;
  target_language: TargetLanguageCode;
  target_label: string;
  asr_profile: AsrProfileCode;
  asr_label: string;
  translator_profile: TranslatorProfileCode;
  translator_label: string;
  asr_ready: boolean;
  translator_ready: boolean;
  system_audio_supported: boolean;
  selected_device: string | null;
  audio_level: number;
  speech_detected: boolean;
  server_running: boolean;
  server_port: number;
  selected_ip: string;
  join_url: string;
  token_required: boolean;
  audience_count: number;
  active_asr_provider: string;
  active_llm_backend: string;
  latency_mode: LatencyModeCode;
  latency_label: string;
  resource_mode: ResourceModeCode;
  resource_label: string;
  church_profile: ChurchProfileCode;
  church_label: string;
  sermon_context: string;
  custom_terms: string;
  models_dir: string;
  captions_version: number;
  captions_unchanged: boolean;
  captions: CaptionEntry[];
  total_captions: number;
}

export function safeParseJson<T>(raw: string, fallback: T): T {
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}
