import {
  Clipboard,
  Scroll,
  Text,
  View,
  cleanup,
  colorScheme,
  computed,
  effect,
  mount,
  openUrl,
  setColorScheme,
  signal,
} from "nsh";
import { Input } from "nsh/base";
import { FileDialog, Window } from "nsh/desktop";
import { LiveCaptionEngine } from "livecaption-native";
import { AudioMeterCanvas } from "./src/components/AudioMeterCanvas";
import { InteractiveButton } from "./src/components/InteractiveButton";
import { ModelPanel } from "./src/components/ModelPanel";
import { QrCodeCanvas } from "./src/components/QrCodeCanvas";
import {
  type AsrProfileCode,
  type AudioDeviceInfo,
  type ChurchProfileCode,
  type ComputePreferenceCode,
  type EngineSnapshot,
  type HardwareReport,
  type LatencyModeCode,
  type ModelStatus,
  type NetworkInterfaceInfo,
  type QrMatrixPayload,
  type ResourceModeCode,
  type TargetLanguageCode,
  type TranslatorProfileCode,
  safeParseJson,
} from "./src/types";

const engine = new LiveCaptionEngine();
const SYSTEM_AUDIO_ID = "__system_audio__";

const DEFAULT_SNAPSHOT: EngineSnapshot = {
  running: false,
  status_text: "初始化中…",
  last_error: null,
  target_language: "mandarin",
  target_label: "華語（繁體中文）",
  asr_profile: "breeze26",
  asr_label: "Breeze-ASR-26（台語＋華語夾雜）",
  translator_profile: "qwen3b",
  translator_label: "Qwen2.5-3B（推薦）",
  asr_ready: false,
  translator_ready: false,
  system_audio_supported: false,
  selected_device: null,
  audio_level: 0,
  speech_detected: false,
  server_running: false,
  server_port: 8765,
  selected_ip: "127.0.0.1",
  join_url: "http://127.0.0.1:8765",
  token_required: true,
  audience_count: 0,
  active_asr_provider: "auto",
  active_llm_backend: "auto",
  latency_mode: "low_latency",
  latency_label: "低延遲即時（5秒切句）",
  resource_mode: "friendly",
  resource_label: "背景友善（留核給 PPT／OBS）",
  church_profile: "general",
  church_label: "一般日常模式",
  sermon_context: "",
  custom_terms: "",
  models_dir: "",
  captions_version: 0,
  captions_unchanged: false,
  captions: [],
  total_captions: 0,
};

const CHURCH_OPTIONS: readonly { code: ChurchProfileCode; short: string; title: string; desc: string }[] = [
  { code: "general", short: "關閉（一般日常）", title: "一般日常", desc: "一般會議／影音使用，不套用教會專詞" },
  { code: "mandarin_church", short: "開啟（教會講道）", title: "教會講道模式", desc: "和合本聖經與教會專詞校正（神／聖靈／主耶穌）" },
];

const TARGET_OPTIONS: readonly { code: TargetLanguageCode; title: string; desc: string }[] = [
  { code: "mandarin", title: "華語字幕（含 AI 錯字校對）", desc: "講華語或台語都能翻成正確繁體華語，自動修掉同音錯字" },
  { code: "taigi", title: "台語漢字（含 AI 錯字校對）", desc: "翻成教育部台語漢字並依語意校正用字" },
  { code: "passthrough", title: "極速直出（不跑 AI 校對）", desc: "只把語音轉成字，不修同音錯字（最省資源）" },
];

function formatLatencyText(ms: number): string {
  if (ms <= 0) return "";
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)} 秒`;
  return `${ms}ms`;
}

function getCaptionBadge(item: { is_final?: boolean; backend_note: string }): {
  label: string;
  bg: string;
  border: string;
  color: string;
} {
  if (item.is_final === false) {
    return { label: "初稿 · 校對中", bg: "#451a03", border: "#f59e0b", color: "#fde68a" };
  }
  if (item.backend_note.includes("講道校正")) {
    return { label: "AI 講道已校對", bg: "#14532d", border: "#22c55e", color: "#86efac" };
  }
  if (item.backend_note.includes(" + ")) {
    return { label: "AI 已校對", bg: "#0c4a6e", border: "#38bdf8", color: "#bae6fd" };
  }
  if (item.backend_note.includes("測試")) {
    return { label: "測試推播", bg: "#1e293b", border: "#64748b", color: "#cbd5e1" };
  }
  return { label: "未校對原字", bg: "#1e293b", border: "#475569", color: "#cbd5e1" };
}

function App() {
  const initialRaw = engine.getSnapshotJson();
  let lastRawSnapshot = initialRaw;
  const initialSnap = safeParseJson(initialRaw, DEFAULT_SNAPSHOT);
  let lastCaptionsVersion = initialSnap.captions_version ?? 0;
  const snapshot = signal<EngineSnapshot>(initialSnap);
  const devices = signal<AudioDeviceInfo[]>(
    safeParseJson(engine.listAudioDevicesJson(), []),
  );
  const interfaces = signal<NetworkInterfaceInfo[]>(
    safeParseJson(engine.listNetworkInterfacesJson(), []),
  );
  const models = signal<ModelStatus[]>(
    safeParseJson(engine.listModelsJson(), []),
  );
  const hardware = signal<HardwareReport | null>(
    safeParseJson(engine.getHardwareReportJson(), null),
  );
  const qrMatrix = signal<QrMatrixPayload | null>(
    safeParseJson(engine.getQrMatrixJson(), null),
  );
  const computePref = signal<ComputePreferenceCode>("auto");
  const sermonContextInput = signal("");
  const customTermsInput = signal("");
  const showPathImport = signal(false);
  const manualPathInput = signal("");
  const draggingFile = signal(false);
  const showAdvanced = signal(false);
  const showModels = signal(false);
  const copiedHint = signal(false);
  const toastMessage = signal<string | null>(null);
  let toastTimer: number | undefined;

  const showToast = (msg: string) => {
    toastMessage.set(msg);
    if (toastTimer !== undefined) {
      clearTimeout(toastTimer);
    }
    toastTimer = setTimeout(() => {
      toastMessage.set(null);
    }, 2400);
  };

  cleanup(() => {
    if (toastTimer !== undefined) clearTimeout(toastTimer);
  });

  const reversedCaptions = computed(() => [...snapshot().captions].reverse());

  const ASR_PACK_MAP: Record<AsrProfileCode, { packId: string; shortName: string; sizeHint: string }> = {
    breeze26: { packId: "breeze-asr-26", shortName: "Breeze-ASR-26", sizeHint: "1.7 GB" },
    qwen3_asr_06b: { packId: "qwen3-asr-0.6b", shortName: "Qwen3-ASR 0.6B", sizeHint: "980 MB" },
    qwen3_asr_17b: { packId: "qwen3-asr-1.7b", shortName: "Qwen3-ASR 1.7B", sizeHint: "2.4 GB" },
    breeze25: { packId: "breeze-asr-25", shortName: "Breeze-ASR-25", sizeHint: "1.7 GB" },
  };

  const missingCoreModels = computed(() => {
    const list = models();
    const asrId = ASR_PACK_MAP[snapshot().asr_profile]?.packId ?? "breeze-asr-26";
    const hasAsr = list.some((m) => m.id === asrId && m.installed);
    const needsLlm = snapshot().target_language !== "passthrough";
    const hasLlm = list.some((m) => m.category === "translator" && m.installed);
    return !hasAsr || (needsLlm && !hasLlm);
  });

  const refreshStatic = (notify = false) => {
    devices.set(safeParseJson(engine.listAudioDevicesJson(), []));
    interfaces.set(safeParseJson(engine.listNetworkInterfacesJson(), []));
    models.set(safeParseJson(engine.listModelsJson(), []));
    hardware.set(safeParseJson(engine.getHardwareReportJson(), null));
    qrMatrix.set(safeParseJson(engine.getQrMatrixJson(), null));
    if (notify) {
      showToast("已重新掃描外部音源、網卡與本機模型");
    }
  };

  const refreshLive = () => {
    const raw = engine.getSnapshotSinceJson(lastCaptionsVersion);
    if (raw !== lastRawSnapshot) {
      lastRawSnapshot = raw;
      const prev = snapshot();
      const next = safeParseJson(raw, DEFAULT_SNAPSHOT);
      if (next.captions_unchanged) {
        next.captions = prev.captions;
      } else {
        lastCaptionsVersion = next.captions_version ?? lastCaptionsVersion;
      }
      snapshot.set(next);
      if (next.join_url !== prev.join_url) {
        qrMatrix.set(safeParseJson(engine.getQrMatrixJson(), null));
      }
    }
    if (showModels() || models().some((m) => m.downloading) || !snapshot().asr_ready) {
      models.set(safeParseJson(engine.listModelsJson(), []));
    }
  };

  const isBusy = computed(
    () => snapshot().running || models().some((m) => m.downloading),
  );
  effect(() => {
    const intervalMs = isBusy() ? 180 : 1500;
    const timer = setInterval(refreshLive, intervalMs);
    cleanup(() => clearInterval(timer));
  });

  const toggleSession = () => {
    if (snapshot().running) {
      engine.stopSession();
      showToast("已停止即時收音與翻譯");
    } else {
      const err = engine.startSession();
      if (err) {
        showToast(`啟動失敗：${err}`);
      } else {
        showToast("已開始即時收音與語音翻譯");
      }
    }
    refreshLive();
  };

  const switchTarget = (code: TargetLanguageCode) => {
    engine.setTargetLanguage(code);
    const label = TARGET_OPTIONS.find((o) => o.code === code)?.title ?? code;
    showToast(`翻譯目標已切換為：${label}`);
    refreshLive();
  };

  const switchAsr = (code: AsrProfileCode) => {
    engine.setAsrProfile(code);
    const meta = ASR_PACK_MAP[code];
    showToast(`已切換語音辨識模型：${meta?.shortName ?? code}`);
    refreshLive();
  };

  const switchTranslator = (code: TranslatorProfileCode) => {
    engine.setTranslatorProfile(code);
    showToast(
      code === "qwen3b"
        ? "已切換翻譯模型：Qwen2.5-3B（精準）"
        : "已切換翻譯模型：Qwen2.5-1.5B（輕量快速）",
    );
    refreshLive();
  };

  const isModelInstalled = (id: string) =>
    models().some((m) => m.id === id && m.installed);

  const activeAsrMeta = computed(
    () => ASR_PACK_MAP[snapshot().asr_profile] ?? ASR_PACK_MAP.breeze26,
  );

  const activeAsrPackId = computed(() => activeAsrMeta().packId);

  const activeAsrModelStatus = computed(() =>
    models().find((m) => m.id === activeAsrPackId()) ?? null,
  );

  const switchCompute = (code: ComputePreferenceCode) => {
    computePref.set(code);
    engine.setComputePreference(code);
    hardware.set(safeParseJson(engine.getHardwareReportJson(), null));
    showToast(code === "auto" ? "已切換為自動偵測 GPU / CPU" : "已切換為強制純 CPU 模式");
    refreshLive();
  };

  const switchLatencyMode = (code: LatencyModeCode) => {
    engine.setLatencyMode(code);
    showToast(
      code === "low_latency"
        ? "已切換為低延遲即時切句（5 秒上限，反應最快）"
        : "已切換為長句精準切句（10 秒上限，語意更完整）",
    );
    refreshLive();
  };

  const switchResourceMode = (code: ResourceModeCode) => {
    engine.setResourceMode(code);
    showToast(
      code === "friendly"
        ? "已切換為背景友善模式（預留核心＋降優先權，不卡 PPT／OBS）"
        : "已切換為全速模式（最高推論效能，建議專機使用）",
    );
    refreshLive();
  };

  const switchChurchProfile = (code: ChurchProfileCode) => {
    engine.setChurchProfile(code);
    const label = CHURCH_OPTIONS.find((o) => o.code === code)?.title ?? code;
    showToast(`講道用語校正已切換為：${label}`);
    refreshLive();
  };

  const applyPreset = (preset: "mandarin_sermon" | "taigi_sermon" | "fast_raw") => {
    if (preset === "mandarin_sermon") {
      engine.setTargetLanguage("mandarin");
      engine.setChurchProfile("mandarin_church");
      const preferredAsr: AsrProfileCode = isModelInstalled("qwen3-asr-0.6b")
        ? "qwen3_asr_06b"
        : isModelInstalled("qwen3-asr-1.7b")
          ? "qwen3_asr_17b"
          : isModelInstalled("breeze-asr-25")
            ? "breeze25"
            : "qwen3_asr_06b";
      engine.setAsrProfile(preferredAsr);
      showToast("已套用「⛪ 華語講道」：華語字幕＋AI 講道錯字校對");
    } else if (preset === "taigi_sermon") {
      engine.setTargetLanguage("mandarin");
      engine.setChurchProfile("mandarin_church");
      engine.setAsrProfile("breeze26");
      showToast("已套用「⛪ 台語講道」：台語轉華語＋教會講道語意校對");
    } else {
      engine.setTargetLanguage("passthrough");
      engine.setChurchProfile("general");
      if (isModelInstalled("qwen3-asr-0.6b")) {
        engine.setAsrProfile("qwen3_asr_06b");
      }
      showToast("已套用「⚡ 會議直出」：極速原字輸出（不跑 AI 校對）");
    }
    refreshLive();
  };

  const applySermonVocabulary = () => {
    engine.setSermonContext(sermonContextInput());
    engine.setCustomTerms(customTermsInput());
    showToast("已套用本日經文背景與專有名詞（即時生效於翻譯與 Qwen3-ASR 熱詞）");
    refreshLive();
  };

  const selectDevice = (dev: AudioDeviceInfo) => {
    engine.selectAudioDevice(dev.id);
    if (snapshot().running) {
      engine.stopSession();
      const err = engine.startSession();
      if (err) {
        showToast(`切換音源失敗：${err}`);
      } else {
        showToast(`已即時切換收音來源：${dev.name}`);
      }
    } else {
      showToast(`已選擇音源：${dev.name}`);
    }
    refreshLive();
  };

  const quickUseSystemAudio = () => {
    const sysDev = devices().find((d) => d.id === SYSTEM_AUDIO_ID);
    if (sysDev) {
      selectDevice(sysDev);
    } else {
      engine.selectAudioDevice(SYSTEM_AUDIO_ID);
      showToast("已選擇電腦系統音訊（Chrome / YouTube 迴路）");
      refreshLive();
    }
  };

  const importPathDirect = (pickedPath: string) => {
    const trimmed = pickedPath.trim().replace(/^["']|["']$/g, "");
    const cleanPath = trimmed.startsWith("file://")
      ? decodeURIComponent(trimmed.replace(/^file:\/\//, ""))
      : trimmed;
    if (!cleanPath) {
      showToast("請輸入有效的本機影片或音訊檔案路徑");
      return;
    }
    const err = engine.analyzeMediaFile(cleanPath);
    if (err) {
      showToast(`檔案測試失敗：${err}`);
    } else {
      showToast("已匯入媒體檔，正在即時辨識與翻譯…");
      showPathImport.set(false);
    }
    refreshLive();
  };

  const importVideoOrAudioFile = () => {
    void FileDialog.openFile({
      title: "選擇要測試辨識與翻譯的影片或音訊檔案",
      buttonLabel: "開始辨識測試",
      filters: [
        {
          name: "影片與音訊檔案",
          extensions: ["mp4", "mov", "mkv", "webm", "mp3", "m4a", "wav", "aac", "flac"],
        },
      ],
    })
      .then((pickedPath) => {
        if (!pickedPath) return;
        importPathDirect(pickedPath);
      })
      .catch((err) => {
        showToast(`開啟檔案視窗失敗：${String(err)}`);
      });
  };

  const selectIp = (ip: string) => {
    engine.selectLanIp(ip);
    qrMatrix.set(safeParseJson(engine.getQrMatrixJson(), null));
    showToast(`已更新 QR Code 區網 IP：${ip}`);
    refreshLive();
  };

  const toggleTokenProtection = () => {
    const next = !snapshot().token_required;
    engine.setTokenRequired(next);
    qrMatrix.set(safeParseJson(engine.getQrMatrixJson(), null));
    showToast(
      next
        ? "已啟用 QR 隨機存取權杖保護（僅掃碼可觀看字幕）"
        : "已切換為公開免權杖模式（同 Wi-Fi 輸入 IP 即可觀看）",
    );
    refreshLive();
  };

  const rotateToken = () => {
    engine.rotateAccessToken();
    qrMatrix.set(safeParseJson(engine.getQrMatrixJson(), null));
    showToast("已重新產生新的隨機存取權杖並更新 QR Code");
    refreshLive();
  };

  const copyJoinUrl = () => {
    void Clipboard.writeText(snapshot().join_url).then(() => {
      copiedHint.set(true);
      showToast(`已複製觀眾加入網址：${snapshot().join_url}`);
      setTimeout(() => copiedHint.set(false), 1800);
    });
  };

  const openViewerInBrowser = () => {
    void openUrl(snapshot().join_url);
    showToast("已於預設瀏覽器開啟觀眾字幕預覽頁");
  };

  const sendDemoCaption = () => {
    const target = snapshot().target_language;
    if (target === "taigi") {
      engine.sendTestCaption(
        "各位朋友大家好，歡迎來到今天的現場活動。",
        "逐家好，歡迎來到今仔日的現場活動。",
      );
    } else if (target === "passthrough") {
      engine.sendTestCaption(
        "逐家好，今仔日我們來測試即時語音轉文字。",
        "逐家好，今仔日我們來測試即時語音轉文字。",
      );
    } else {
      engine.sendTestCaption(
        "逐家好，今仔日遮爾歡喜會當佮大家見面。",
        "大家好，今天非常高興能夠跟大家見面。",
      );
    }
    showToast("已推播測試字幕至主控端與所有連線手機");
    refreshLive();
  };

  const isSystemAudioSelected = computed(() => {
    const sel = snapshot().selected_device ?? "";
    return sel === SYSTEM_AUDIO_ID || sel.includes("電腦系統音訊");
  });

  return (
    <View
      class="bg-background"
      onFileDragEnter={() => draggingFile.set(true)}
      onFileDragLeave={() => draggingFile.set(false)}
      onFileDrop={(e) => {
        draggingFile.set(false);
        const firstUri = e.uris[0] ?? e.links[0];
        if (firstUri) {
          importPathDirect(firstUri);
        } else {
          showToast("未偵測到拖放檔案路徑（Linux Wayland 可改用「路徑匯入」貼上路徑）");
        }
      }}
      style={{
        flex: 1,
        padding: 16,
        gap: 12,
        borderWidth: draggingFile() ? 2 : 0,
        borderColor: draggingFile() ? "#38bdf8" : "transparent",
      }}
    >
      {/* 頂部主控狀態列 */}
      <View
        class="bg-card border-border"
        style={{
          flexDirection: "row",
          alignItems: "center",
          justifyContent: "space-between",
          paddingHorizontal: 16,
          paddingVertical: 12,
          borderRadius: 12,
          borderWidth: 1,
          gap: 12,
        }}
      >
        <View style={{ gap: 2, flex: 1 }}>
          <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
            <Text class="text-foreground" style={{ fontSize: 18, fontWeight: "700" }}>
              LiveCaption 即時語音翻譯主控台
            </Text>
            <View
              style={{
                paddingHorizontal: 9,
                paddingVertical: 3,
                borderRadius: 999,
                backgroundColor: snapshot().running ? "#14532d" : "#1e293b",
                borderWidth: 1,
                borderColor: snapshot().running ? "#22c55e" : "#334155",
              }}
            >
              <Text
                style={{
                  fontSize: 11,
                  fontWeight: "700",
                  color: snapshot().running ? "#86efac" : "#cbd5e1",
                }}
              >
                {snapshot().running ? "● 即時收音辨識中" : "○ 待命"}
              </Text>
            </View>
          </View>
          <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
            {snapshot().status_text}
          </Text>
        </View>

        <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
          <InteractiveButton
            variant="secondary"
            selected={showModels()}
            onPress={() => {
              showModels.update((v) => !v);
              refreshStatic(false);
            }}
          >
            <Text style={{ color: "#f8fafc", fontSize: 13, fontWeight: "600" }}>
              {showModels() ? "回主控台" : missingCoreModels() ? "模型管理 (!)" : "模型管理"}
            </Text>
          </InteractiveButton>

          <InteractiveButton
            variant="secondary"
            onPress={() => {
              const next = colorScheme() === "dark" ? "light" : "dark";
              setColorScheme(next);
              showToast(next === "dark" ? "已切換為深色主題" : "已切換為淺色主題");
            }}
          >
            <Text style={{ color: "#f8fafc", fontSize: 13, fontWeight: "600" }}>
              {colorScheme() === "dark" ? "淺色模式" : "深色模式"}
            </Text>
          </InteractiveButton>

          <InteractiveButton
            variant={snapshot().running ? "danger" : "primary"}
            onPress={toggleSession}
          >
            <Text style={{ color: "#ffffff", fontSize: 13, fontWeight: "700" }}>
              {snapshot().running ? "■ 停止收音" : "▶ 開始即時辨識與翻譯"}
            </Text>
          </InteractiveButton>
        </View>
      </View>

      {/* 互動操作即時回饋橫幅（Toast） */}
      <If when={toastMessage()}>
        {(msg) => (
          <View
            style={{
              backgroundColor: "#0c4a6e",
              borderColor: "#38bdf8",
              borderWidth: 1,
              borderRadius: 9,
              paddingHorizontal: 14,
              paddingVertical: 8,
              flexDirection: "row",
              alignItems: "center",
              justifyContent: "space-between",
            }}
          >
            <Text style={{ color: "#e0f2fe", fontSize: 12, fontWeight: "600" }}>
              ✓ {msg()}
            </Text>
            <Text style={{ color: "#7dd3fc", fontSize: 11 }}>
              LiveCaption
            </Text>
          </View>
        )}
      </If>

      {/* 錯誤提示橫幅 */}
      <If when={snapshot().last_error}>
        {(err) => (
          <View
            style={{
              backgroundColor: "#450a0a",
              borderColor: "#ef4444",
              borderWidth: 1,
              borderRadius: 10,
              paddingHorizontal: 14,
              paddingVertical: 10,
            }}
          >
            <Text style={{ color: "#fecaca", fontSize: 13 }}>{err()}</Text>
          </View>
        )}
      </If>

      {/* 主內容區 */}
      <If
        when={showModels()}
        else={
          <View style={{ flex: 1, flexDirection: "row", gap: 14 }}>
            {/* 左側：外部／Chrome 影片音源監測 + 即時字幕與翻譯輸出串流 */}
            <View style={{ flex: 1, gap: 12 }}>
              <View
                class="bg-card border-border"
                style={{
                  borderRadius: 12,
                  borderWidth: 1,
                  padding: 12,
                  gap: 10,
                }}
              >
                <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <View style={{ flex: 1, gap: 2 }}>
                    <Text class="text-foreground" style={{ fontSize: 13, fontWeight: "700" }}>
                      目前音源：{snapshot().selected_device ?? "系統預設輸入"}
                    </Text>
                    <Text class="text-muted-foreground" style={{ fontSize: 11 }}>
                      {snapshot().system_audio_supported
                        ? "想用 Chrome / YouTube 影片測試？點選右側「Chrome 影片音訊」直接擷取系統聲音，或匯入本機影片檔。"
                        : "目前環境未偵測到系統音訊迴路工具（Linux 可安裝 pipewire-pulse / pulseaudio-utils），請選用麥克風或直接匯入本機影片／音訊檔。"}
                    </Text>
                  </View>

                  <View style={{ flexDirection: "row", gap: 6 }}>
                    <If when={snapshot().system_audio_supported}>
                      <InteractiveButton
                        variant={isSystemAudioSelected() ? "primary" : "accent"}
                        onPress={quickUseSystemAudio}
                      >
                        <Text style={{ color: "#ffffff", fontSize: 12, fontWeight: "700" }}>
                          {isSystemAudioSelected() ? "✓ Chrome 影片音訊" : "擷取 Chrome 音訊"}
                        </Text>
                      </InteractiveButton>
                    </If>

                    <InteractiveButton variant="secondary" onPress={importVideoOrAudioFile}>
                      <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
                        匯入影片／音訊
                      </Text>
                    </InteractiveButton>

                    <InteractiveButton
                      variant="secondary"
                      selected={showPathImport()}
                      onPress={() => showPathImport.update((v) => !v)}
                    >
                      <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
                        路徑匯入
                      </Text>
                    </InteractiveButton>

                    <InteractiveButton variant="secondary" onPress={sendDemoCaption}>
                      <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
                        推播測試字幕
                      </Text>
                    </InteractiveButton>

                    <InteractiveButton
                      variant="secondary"
                      onPress={() => {
                        engine.clearCaptions();
                        showToast("已清空主控端與觀眾手機字幕");
                        refreshLive();
                      }}
                    >
                      <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
                        清空
                      </Text>
                    </InteractiveButton>
                  </View>
                </View>

                <If when={showPathImport()}>
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                    <Input
                      value={manualPathInput()}
                      onChange={(e) => manualPathInput.set(e.value)}
                      onSubmit={(e) => importPathDirect(e.text)}
                      placeholder="貼上本機檔案絕對路徑，例如 /home/user/sermon.wav（按 Enter 開始）"
                      style={{
                        flex: 1,
                        backgroundColor: "#0f172a",
                        color: "#f8fafc",
                        borderColor: "#38bdf8",
                        borderWidth: 1,
                        borderRadius: 8,
                        paddingHorizontal: 10,
                        paddingVertical: 6,
                        fontSize: 12,
                      }}
                    />
                    <InteractiveButton
                      variant="primary"
                      onPress={() => importPathDirect(manualPathInput())}
                    >
                      <Text style={{ color: "#ffffff", fontSize: 12, fontWeight: "700" }}>
                        開始辨識
                      </Text>
                    </InteractiveButton>
                  </View>
                </If>

                <AudioMeterCanvas
                  level={() => snapshot().audio_level}
                  speechDetected={() => snapshot().speech_detected}
                  running={() => snapshot().running}
                />
              </View>

              {/* 缺少語音辨識（ASR）模型時的明確提醒與一鍵下載卡片 */}
              <If when={!snapshot().asr_ready}>
                <View
                  style={{
                    backgroundColor: "#451a03",
                    borderColor: "#f59e0b",
                    borderWidth: 1.5,
                    borderRadius: 12,
                    padding: 12,
                    gap: 8,
                  }}
                >
                  <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                    <View style={{ flex: 1, gap: 2 }}>
                      <Text style={{ color: "#fde68a", fontSize: 13, fontWeight: "700" }}>
                        ⚠ 尚未下載語音辨識模型：{snapshot().asr_label}
                      </Text>
                      <Text style={{ color: "#fcd34d", fontSize: 12 }}>
                        需要語音辨識模型（ASR）把聲音轉成文字，內嵌 Qwen 才能接續翻譯。點右側按鈕即可下載（約 {activeAsrMeta().sizeHint}）。
                      </Text>
                    </View>
                    <InteractiveButton
                      variant="primary"
                      disabled={!!activeAsrModelStatus()?.downloading}
                      onPress={() => {
                        const packId = activeAsrPackId();
                        engine.downloadModel(packId);
                        showToast(`已開始下載語音辨識模型：${packId}`);
                        refreshLive();
                      }}
                    >
                      <Text style={{ color: "#ffffff", fontSize: 12, fontWeight: "700" }}>
                        {activeAsrModelStatus()?.downloading
                          ? `下載中 ${Math.round((activeAsrModelStatus()?.download_progress ?? 0) * 100)}%`
                          : `立即下載 ${activeAsrMeta().shortName}`}
                      </Text>
                    </InteractiveButton>
                  </View>
                </View>
              </If>

              {/* 即時翻譯字幕紀錄區 */}
              <View
                class="bg-card border-border"
                style={{
                  flex: 1,
                  borderRadius: 12,
                  borderWidth: 1,
                  padding: 14,
                  gap: 10,
                }}
              >
                <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
                  <Text class="text-foreground" style={{ fontSize: 14, fontWeight: "700" }}>
                    即時字幕輸出（目前目標：{snapshot().target_label}）
                  </Text>
                  <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
                    累計 {snapshot().total_captions} 句
                  </Text>
                </View>

                <Scroll style={{ flex: 1 }} contentStyle={{ gap: 10, paddingBottom: 16 }}>
                  <If
                    when={reversedCaptions().length > 0}
                    else={
                      <View style={{ paddingVertical: 44, alignItems: "center", gap: 8 }}>
                        <Text class="text-muted-foreground" style={{ fontSize: 15, fontWeight: "600" }}>
                          尚無字幕輸出
                        </Text>
                        <Text class="text-muted-foreground" style={{ fontSize: 12, textAlign: "center", lineHeight: 20 }}>
                          實測方式 1：點「擷取 Chrome 音訊」→ 播放 YouTube 台語／華語影片 → 按「▶ 開始即時辨識與翻譯」{"\n"}
                          實測方式 2：點「匯入影片／音訊」直接挑選電腦上的 .mp4 / .mp3 / .wav 檔案測試
                        </Text>
                      </View>
                    }
                  >
                    <Each of={reversedCaptions()} key={(item) => item.id}>
                      {(item, idx) => {
                        const badge = () => getCaptionBadge(item());
                        const latencyText = () => formatLatencyText(item().latency_ms);
                        return (
                          <View
                            class={idx() === 0 ? "bg-muted border-primary" : "bg-background border-border"}
                            style={{
                              borderRadius: 10,
                              borderWidth: idx() === 0 ? 1.5 : 1,
                              padding: 12,
                              gap: 6,
                            }}
                          >
                            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                              <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                                <Text class="text-muted-foreground" style={{ fontSize: 11 }}>
                                  {item().timestamp}
                                </Text>
                                <View
                                  style={{
                                    backgroundColor: badge().bg,
                                    borderColor: badge().border,
                                    borderWidth: 1,
                                    paddingHorizontal: 6,
                                    paddingVertical: 1,
                                    borderRadius: 999,
                                  }}
                                >
                                  <Text style={{ color: badge().color, fontSize: 10, fontWeight: "700" }}>
                                    {badge().label}
                                  </Text>
                                </View>
                              </View>
                              <If when={latencyText().length > 0}>
                                <Text class="text-muted-foreground" style={{ fontSize: 11 }}>
                                  耗時 {latencyText()}
                                </Text>
                              </If>
                            </View>
                            <Text class="text-foreground" style={{ fontSize: 18, fontWeight: "700", lineHeight: 26 }}>
                              {item().translated}
                            </Text>
                            <If when={item().original !== item().translated}>
                              <Text class="text-muted-foreground" style={{ fontSize: 12, lineHeight: 18 }}>
                                原始辨識：{item().original}
                              </Text>
                            </If>
                          </View>
                        );
                      }}
                    </Each>
                  </If>
                </Scroll>
              </View>
            </View>

            {/* 右側主控側欄：QR Code 觀眾加入 + 翻譯目標語言 + 外部／系統音源 + 硬體/模型設定 */}
            <Scroll style={{ width: 350 }} contentStyle={{ gap: 12, paddingBottom: 16 }}>
              {/* QR Code 區網字幕加入卡 */}
              <View
                class="bg-card border-border"
                style={{
                  borderRadius: 12,
                  borderWidth: 1,
                  padding: 14,
                  gap: 10,
                  alignItems: "center",
                }}
              >
                <View style={{ width: "100%", flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                  <Text class="text-foreground" style={{ fontSize: 14, fontWeight: "700" }}>
                    掃描 QR Code 加入字幕
                  </Text>
                  <View
                    style={{
                      backgroundColor: "#0c4a6e",
                      borderColor: "#38bdf8",
                      borderWidth: 1,
                      paddingHorizontal: 8,
                      paddingVertical: 2,
                      borderRadius: 999,
                    }}
                  >
                    <Text style={{ color: "#bae6fd", fontSize: 11, fontWeight: "700" }}>
                      在線觀眾：{snapshot().audience_count} 人
                    </Text>
                  </View>
                </View>

                <QrCodeCanvas matrix={qrMatrix} size={172} />

                <Text class="text-foreground" style={{ fontSize: 13, fontWeight: "700" }}>
                  {snapshot().join_url}
                </Text>
                <Text class="text-muted-foreground" style={{ fontSize: 11, textAlign: "center" }}>
                  請讓觀眾手機連上同一個 Wi-Fi 後掃碼即可觀看即時字幕
                </Text>

                <View style={{ flexDirection: "row", gap: 8, width: "100%" }}>
                  <InteractiveButton
                    variant="secondary"
                    style={{ flex: 1, alignItems: "center" }}
                    onPress={copyJoinUrl}
                  >
                    <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
                      {copiedHint() ? "✓ 已複製網址" : "複製網址"}
                    </Text>
                  </InteractiveButton>
                  <InteractiveButton
                    variant="secondary"
                    style={{ flex: 1, alignItems: "center" }}
                    onPress={openViewerInBrowser}
                  >
                    <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "600" }}>
                      瀏覽器預覽
                    </Text>
                  </InteractiveButton>
                </View>

                <View style={{ flexDirection: "row", gap: 6, width: "100%" }}>
                  <InteractiveButton
                    variant="chip"
                    selected={snapshot().token_required}
                    style={{ flex: 1, alignItems: "center" }}
                    onPress={toggleTokenProtection}
                  >
                    <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                      {snapshot().token_required ? "🔒 權杖保護：開" : "🔓 公開免權杖"}
                    </Text>
                  </InteractiveButton>
                  <If when={snapshot().token_required}>
                    <InteractiveButton
                      variant="chip"
                      style={{ alignItems: "center" }}
                      onPress={rotateToken}
                    >
                      <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "600" }}>
                        換新權杖
                      </Text>
                    </InteractiveButton>
                  </If>
                </View>

                <If when={interfaces().length > 1}>
                  <View style={{ width: "100%", gap: 4 }}>
                    <Text class="text-muted-foreground" style={{ fontSize: 11 }}>
                      切換本機 Wi-Fi 網卡 IP：
                    </Text>
                    <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
                      <Each of={interfaces()} key={(iface) => `${iface.name}-${iface.ip}`}>
                        {(iface) => (
                          <InteractiveButton
                            variant="chip"
                            selected={iface().ip === snapshot().selected_ip}
                            onPress={() => selectIp(iface().ip)}
                          >
                            <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "600" }}>
                              {iface().ip}
                            </Text>
                          </InteractiveButton>
                        )}
                      </Each>
                    </View>
                  </View>
                </If>
              </View>

              {/* 整合後的「聚會情境與字幕設定」單一卡片（免懂技術名詞） */}
              <View
                class="bg-card border-border"
                style={{
                  borderRadius: 12,
                  borderWidth: 1,
                  padding: 14,
                  gap: 10,
                }}
              >
                <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                  <Text class="text-foreground" style={{ fontSize: 14, fontWeight: "700" }}>
                    聚會情境與字幕設定
                  </Text>
                  <View
                    style={{
                      backgroundColor:
                        snapshot().target_language === "passthrough" || !snapshot().translator_ready
                          ? "#451a03"
                          : "#14532d",
                      borderColor:
                        snapshot().target_language === "passthrough" || !snapshot().translator_ready
                          ? "#f59e0b"
                          : "#22c55e",
                      borderWidth: 1,
                      paddingHorizontal: 7,
                      paddingVertical: 1,
                      borderRadius: 999,
                    }}
                  >
                    <Text
                      style={{
                        color:
                          snapshot().target_language === "passthrough" || !snapshot().translator_ready
                            ? "#fde68a"
                            : "#86efac",
                        fontSize: 10,
                        fontWeight: "700",
                      }}
                    >
                      {snapshot().target_language === "passthrough"
                        ? "未開 AI 校對"
                        : !snapshot().translator_ready
                          ? "缺校對模型"
                          : "AI 語意校對中"}
                    </Text>
                  </View>
                </View>

                <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600" }}>
                  一鍵套用情境（自動配好模型與校正）
                </Text>
                <View style={{ flexDirection: "row", gap: 6 }}>
                  <InteractiveButton
                    variant="chip"
                    selected={
                      snapshot().target_language === "mandarin" &&
                      snapshot().church_profile === "mandarin_church" &&
                      snapshot().asr_profile !== "breeze26"
                    }
                    style={{ flex: 1, alignItems: "center" }}
                    onPress={() => applyPreset("mandarin_sermon")}
                  >
                    <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                      ⛪ 華語講道
                    </Text>
                  </InteractiveButton>
                  <InteractiveButton
                    variant="chip"
                    selected={
                      snapshot().target_language === "mandarin" &&
                      snapshot().church_profile === "mandarin_church" &&
                      snapshot().asr_profile === "breeze26"
                    }
                    style={{ flex: 1, alignItems: "center" }}
                    onPress={() => applyPreset("taigi_sermon")}
                  >
                    <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                      ⛪ 台語講道
                    </Text>
                  </InteractiveButton>
                  <InteractiveButton
                    variant="chip"
                    selected={
                      snapshot().target_language === "passthrough" &&
                      snapshot().church_profile === "general"
                    }
                    style={{ flex: 1, alignItems: "center" }}
                    onPress={() => applyPreset("fast_raw")}
                  >
                    <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                      ⚡ 會議直出
                    </Text>
                  </InteractiveButton>
                </View>

                <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600" }}>
                  字幕處理方式
                </Text>
                <View style={{ gap: 6 }}>
                  <Each of={TARGET_OPTIONS} key={(opt) => opt.code}>
                    {(opt) => {
                      const active = () => snapshot().target_language === opt().code;
                      return (
                        <InteractiveButton
                          variant="option"
                          selected={active()}
                          onPress={() => switchTarget(opt().code)}
                        >
                          <View style={{ gap: 2 }}>
                            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                              <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "700" }}>
                                {opt().title}
                              </Text>
                              <If when={active()}>
                                <Text style={{ color: "#bae6fd", fontSize: 10, fontWeight: "700" }}>
                                  ✓ 使用中
                                </Text>
                              </If>
                            </View>
                            <Text style={{ color: active() ? "#e0f2fe" : "#94a3b8", fontSize: 10 }}>
                              {opt().desc}
                            </Text>
                          </View>
                        </InteractiveButton>
                      );
                    }}
                  </Each>
                </View>

                <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600" }}>
                  教會講道專詞校正
                </Text>
                <View style={{ flexDirection: "row", gap: 6 }}>
                  <Each of={CHURCH_OPTIONS} key={(opt) => opt.code}>
                    {(opt) => (
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().church_profile === opt().code}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchChurchProfile(opt().code)}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {opt().short}
                        </Text>
                      </InteractiveButton>
                    )}
                  </Each>
                </View>

                <If when={snapshot().church_profile !== "general" && snapshot().target_language === "passthrough"}>
                  <View
                    style={{
                      backgroundColor: "#451a03",
                      borderColor: "#f59e0b",
                      borderWidth: 1,
                      borderRadius: 9,
                      padding: 9,
                      gap: 6,
                    }}
                  >
                    <Text style={{ color: "#fde68a", fontSize: 11, lineHeight: 16 }}>
                      ⚠ 目前選在「極速直出」，系統已跳過 AI 語意校對，僅會套用固定詞表。
                    </Text>
                    <InteractiveButton
                      variant="primary"
                      style={{ alignItems: "center", paddingVertical: 5 }}
                      onPress={() => switchTarget("mandarin")}
                    >
                      <Text style={{ color: "#ffffff", fontSize: 11, fontWeight: "700" }}>
                        改用「華語字幕（含 AI 錯字校對）」
                      </Text>
                    </InteractiveButton>
                  </View>
                </If>

                <If
                  when={
                    snapshot().church_profile !== "general" &&
                    snapshot().target_language !== "passthrough" &&
                    !snapshot().translator_ready
                  }
                >
                  <View
                    style={{
                      backgroundColor: "#451a03",
                      borderColor: "#f59e0b",
                      borderWidth: 1,
                      borderRadius: 9,
                      padding: 9,
                      gap: 4,
                    }}
                  >
                    <Text style={{ color: "#fde68a", fontSize: 11, lineHeight: 16 }}>
                      ⚠ 尚未下載 AI 校對模型，請點右上角「模型管理」下載 Qwen2.5 才能啟用語意校對。
                    </Text>
                  </View>
                </If>

                <If when={snapshot().church_profile !== "general"}>
                  <View style={{ gap: 6 }}>
                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600" }}>
                      本日經文／講題（選填）
                    </Text>
                    <Input
                      value={sermonContextInput()}
                      onChange={(e) => sermonContextInput.set(e.value)}
                      placeholder="例：以弗所書 5:22-29；羅馬書 8 章"
                      style={{
                        backgroundColor: "#0f172a",
                        color: "#f8fafc",
                        borderColor: "#334155",
                        borderWidth: 1,
                        borderRadius: 8,
                        paddingHorizontal: 10,
                        paddingVertical: 7,
                        fontSize: 12,
                      }}
                    />

                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600" }}>
                      本場專有名詞（逗號分隔，建議 10 詞內）
                    </Text>
                    <Input
                      value={customTermsInput()}
                      onChange={(e) => customTermsInput.set(e.value)}
                      placeholder="例：洗腳禮, 聖餐禮, 王傳道, 恩典教會"
                      style={{
                        backgroundColor: "#0f172a",
                        color: "#f8fafc",
                        borderColor: "#334155",
                        borderWidth: 1,
                        borderRadius: 8,
                        paddingHorizontal: 10,
                        paddingVertical: 7,
                        fontSize: 12,
                      }}
                    />

                    <InteractiveButton
                      variant="accent"
                      style={{ alignItems: "center" }}
                      onPress={applySermonVocabulary}
                    >
                      <Text style={{ color: "#ffffff", fontSize: 12, fontWeight: "700" }}>
                        套用本場經文與名詞
                      </Text>
                    </InteractiveButton>
                  </View>
                </If>
              </View>

              {/* 外部音源與系統迴路輸入清單 */}
              <View
                class="bg-card border-border"
                style={{
                  borderRadius: 12,
                  borderWidth: 1,
                  padding: 14,
                  gap: 8,
                }}
              >
                <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                  <Text class="text-foreground" style={{ fontSize: 14, fontWeight: "700" }}>
                    音源輸入裝置（含系統音訊）
                  </Text>
                  <InteractiveButton variant="chip" onPress={() => refreshStatic(true)}>
                    <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "600" }}>
                      重新整理
                    </Text>
                  </InteractiveButton>
                </View>

                <If
                  when={devices().length > 0}
                  else={
                    <Text class="text-muted-foreground" style={{ fontSize: 12 }}>
                      未偵測到音訊輸入裝置，請插入錄音介面或麥克風後按「重新整理」。
                    </Text>
                  }
                >
                  <Each of={devices()} key={(dev) => dev.id}>
                    {(dev) => {
                      const isSys = () => dev().id === SYSTEM_AUDIO_ID;
                      const active = () =>
                        snapshot().selected_device === dev().name ||
                        snapshot().selected_device === dev().id;
                      return (
                        <InteractiveButton
                          variant="option"
                          selected={active()}
                          onPress={() => selectDevice(dev())}
                        >
                          <View style={{ gap: 2 }}>
                            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                              <Text style={{ color: "#f8fafc", fontSize: 12, fontWeight: "700", flex: 1 }}>
                                {dev().name}
                                {dev().is_default ? "（預設）" : ""}
                              </Text>
                              <If when={isSys()}>
                                <View
                                  style={{
                                    backgroundColor: "#0f766e",
                                    paddingHorizontal: 6,
                                    paddingVertical: 1,
                                    borderRadius: 999,
                                  }}
                                >
                                  <Text style={{ color: "#ccfbf1", fontSize: 10, fontWeight: "700" }}>
                                    影片實測
                                  </Text>
                                </View>
                              </If>
                            </View>
                            <Text style={{ color: active() ? "#e0f2fe" : "#94a3b8", fontSize: 10 }}>
                              {isSys()
                                ? "直接擷取 Chrome / YouTube / 電腦播放聲音（免虛擬線材）"
                                : `${dev().sample_rate} Hz · ${dev().channels}ch`}
                            </Text>
                          </View>
                        </InteractiveButton>
                      );
                    }}
                  </Each>
                </If>
              </View>

              {/* 折疊式進階引擎設定（預設收合，平時只顯示一行白話摘要） */}
              <View
                class="bg-card border-border"
                style={{
                  borderRadius: 12,
                  borderWidth: 1,
                  padding: 14,
                  gap: 8,
                }}
              >
                <InteractiveButton
                  variant="secondary"
                  selected={showAdvanced()}
                  onPress={() => showAdvanced.update((v) => !v)}
                >
                  <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
                    <Text style={{ color: "#f8fafc", fontSize: 13, fontWeight: "700" }}>
                      ⚙ 進階引擎設定（模型／速度／硬體）
                    </Text>
                    <Text style={{ color: "#94a3b8", fontSize: 11, fontWeight: "700" }}>
                      {showAdvanced() ? "▲ 收合" : "▼ 展開"}
                    </Text>
                  </View>
                </InteractiveButton>

                <Text class="text-muted-foreground" style={{ fontSize: 11 }}>
                  語音：{activeAsrMeta().shortName} ｜ 校對：{snapshot().translator_profile === "qwen3b" ? "Qwen2.5-3B" : "Qwen2.5-1.5B"} ｜ {snapshot().resource_mode === "friendly" ? "背景友善" : "全速"}
                </Text>

                <If when={showAdvanced()}>
                  <View style={{ gap: 8, marginTop: 4 }}>
                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600" }}>
                      1. 語音轉文字模型（ASR）
                    </Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().asr_profile === "breeze26"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchAsr("breeze26")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {isModelInstalled("breeze-asr-26") ? "✓ " : ""}Breeze-26 台語強
                        </Text>
                      </InteractiveButton>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().asr_profile === "qwen3_asr_06b"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchAsr("qwen3_asr_06b")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {isModelInstalled("qwen3-asr-0.6b") ? "✓ " : ""}Qwen3 0.6B 快
                        </Text>
                      </InteractiveButton>
                    </View>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().asr_profile === "qwen3_asr_17b"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchAsr("qwen3_asr_17b")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {isModelInstalled("qwen3-asr-1.7b") ? "✓ " : ""}Qwen3 1.7B 準
                        </Text>
                      </InteractiveButton>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().asr_profile === "breeze25"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchAsr("breeze25")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {isModelInstalled("breeze-asr-25") ? "✓ " : ""}Breeze-25 華語
                        </Text>
                      </InteractiveButton>
                    </View>

                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600", marginTop: 2 }}>
                      2. AI 校對與翻譯模型（內嵌 Qwen）
                    </Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().translator_profile === "qwen3b"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchTranslator("qwen3b")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {isModelInstalled("qwen25-3b-gguf") ? "✓ " : ""}Qwen2.5-3B 精準
                        </Text>
                      </InteractiveButton>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().translator_profile === "qwen1.5b"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchTranslator("qwen1.5b")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          {isModelInstalled("qwen25-1.5b-gguf") ? "✓ " : ""}Qwen2.5-1.5B 快速
                        </Text>
                      </InteractiveButton>
                    </View>

                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600", marginTop: 2 }}>
                      3. 切句速度（即時生效）
                    </Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().latency_mode === "low_latency"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchLatencyMode("low_latency")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          低延遲即時（5秒）
                        </Text>
                      </InteractiveButton>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().latency_mode === "accurate"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchLatencyMode("accurate")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          長句精準（10秒）
                        </Text>
                      </InteractiveButton>
                    </View>

                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600", marginTop: 2 }}>
                      4. 系統資源配額（保護 PPT／OBS／瀏覽器）
                    </Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().resource_mode === "friendly"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchResourceMode("friendly")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          背景友善（留核）
                        </Text>
                      </InteractiveButton>
                      <InteractiveButton
                        variant="chip"
                        selected={snapshot().resource_mode === "max_performance"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchResourceMode("max_performance")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          全速模式
                        </Text>
                      </InteractiveButton>
                    </View>

                    <Text class="text-muted-foreground" style={{ fontSize: 11, fontWeight: "600", marginTop: 2 }}>
                      5. 運算後端
                    </Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <InteractiveButton
                        variant="chip"
                        selected={computePref() === "auto"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchCompute("auto")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          自動偵測 GPU/CPU
                        </Text>
                      </InteractiveButton>
                      <InteractiveButton
                        variant="chip"
                        selected={computePref() === "cpu"}
                        style={{ flex: 1, alignItems: "center" }}
                        onPress={() => switchCompute("cpu")}
                      >
                        <Text style={{ color: "#f8fafc", fontSize: 11, fontWeight: "700" }}>
                          強制純 CPU
                        </Text>
                      </InteractiveButton>
                    </View>

                    <Text class="text-muted-foreground" style={{ fontSize: 10 }}>
                      ASR：{snapshot().active_asr_provider}（{snapshot().asr_ready ? "已就緒" : "未下載"}）
                    </Text>
                    <Text class="text-muted-foreground" style={{ fontSize: 10 }}>
                      校對：{snapshot().active_llm_backend}（{snapshot().translator_ready ? "已就緒" : "未下載"}）
                    </Text>
                  </View>
                </If>
              </View>
            </Scroll>
          </View>
        }
      >
        <ModelPanel
          models={models}
          modelsDir={() => snapshot().models_dir}
          hardware={hardware}
          onDownload={(packId) => {
            engine.downloadModel(packId);
            showToast(`已開始下載開源模型：${packId}`);
            refreshLive();
          }}
          onRefresh={() => refreshStatic(true)}
          onClose={() => showModels.set(false)}
        />
      </If>
    </View>
  );
}

mount(() => (
  <Window
    id="main"
    title="LiveCaption — 即時國台語語音翻譯主控台"
    defaultSize={{ width: 1200, height: 780 }}
    minSize={{ width: 940, height: 640 }}
  >
    {App}
  </Window>
));
