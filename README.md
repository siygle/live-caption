# LiveCaption — 即時國台語語音翻譯字幕系統（Native Shell TSX + Rust）

使用 **Longbridge Native Shell (`nsh >= 0.11.1`)** 打造的真原生桌面應用程式（Windows 為 **Win32 + Direct2D / DirectWrite**，macOS 為 **AppKit**，Linux 為 **GTK4**），整合全開源、**零外部服務依賴**的本機即時語音辨識（ASR）、基督教聚會講道專用校正模式與台語 ⇄ 華語即時翻譯引擎，並內建同 Wi-Fi 區網 **QR Code 觀眾即時字幕網頁**。

---

## 核心特色

1. **真原生桌面介面（Native Shell TSX + Rust `nshm`）**
   - UI 以 TSX 撰寫，具備明確 hover / active 觸覺按壓回饋與即時 Toast 狀態提示；底層音訊擷取、AI 推論、講道校正、繁體轉換、QR Code 編碼與 HTTP/WebSocket 字幕廣播全部以 Rust 編譯進單一原生模組（`ext/livecaption-native`）。
2. **零外部依賴的開源 AI 管線＋雙執行緒低延遲加速**
   - **VAD（語音端點偵測）**：內嵌 `sherpa-onnx`（**Silero VAD** ONNX，未下載模型前自動啟用內建自適應能量 VAD），支援「**低延遲即時（5 秒切句）**」與「**長句精準（10 秒切句）**」即時切換。
   - **四款開源語音辨識（ASR）模型一鍵切換**：內嵌 `sherpa-onnx`，原生支援：
     - **聯發科 `Breeze-ASR-26` (INT8 ONNX)**：Apache 2.0，專為台灣台語與國台語夾雜特調
     - **阿里 `Qwen3-ASR 0.6B` (INT8 ONNX)**：輕量快速（~980 MB），純 CPU 華語即時首選，支援精簡講道熱詞與外洩防護
     - **阿里 `Qwen3-ASR 1.7B` (INT8 ONNX)**：高精準度（~2.4 GB），支援華語＋閩南語（台語）＋多語言
     - **聯發科 `Breeze-ASR-25` (INT8 ONNX)**：台灣華語／中英夾雜演講專用
   - **兩階段漸進顯示＋常駐 KV-Cache 即時翻譯（零 Ollama / 零 Python）**：
     - 直接於 Rust 進程內連結 **`llama-cpp-2` (`llama.cpp`)**，載入量化 GGUF 模型（支援 **`Qwen2.5-3B-Instruct`** 與純 CPU 筆電首選 **`Qwen2.5-1.5B-Instruct`**）。
     - **ASR 與 LLM 雙執行緒並行**：ASR 一出字立刻推送初稿字幕至桌面與觀眾手機，LLM 完成校正翻譯後原地平滑更新為定稿，並常駐 `LlamaContext` 重用系統提示詞 KV-Cache，且在純 CPU 高負載時自動防止翻譯佇列積壓。
     - **目標語言即時切換**：**華語（繁體中文）**、**台語（教育部台語漢字）**、**純辨識（原語直出）**。
   - **基督教聚會講道專用校正模式**：
     - 支援 **一般日常**、**長老教會（上帝／聖神／主日禮拜）**、**國語教會（神／聖靈／主日崇拜）** 切換。
     - 支援開講前輸入 **本日經文／講道主題** 與 **自訂教會專有名詞**，搭配零延遲聖經／聖禮諧音校正表、最小幅度校正提示詞與重複迴圈截斷保護。
   - **強制台灣繁體中文輸出**：內嵌純 Rust `zhconv`，所有 ASR 原語與譯文皆自動轉換為台灣繁體中文。
3. **跨顯卡與 CPU 自動偵測＋安全降級**
   - **Windows**：ASR 自動依序嘗試 `CUDA → DirectML → CPU`；翻譯引擎預設編譯 **Vulkan**（支援 NVIDIA / AMD / Intel GPU），無顯卡自動降級 CPU。
   - **macOS**：INT8 ONNX ASR 由 Apple Silicon 多執行緒 CPU 穩定加速；翻譯引擎自動啟用 **Metal**，失敗自動降級 CPU。
   - **Linux**：ASR 使用 `sherpa-onnx` 共享函式庫（CUDA → CPU）；翻譯引擎預設編譯 **Vulkan**（無顯卡自動降級 CPU）。
4. **外部音源、系統／Chrome 影片迴路與媒體檔測試**
   - 支援 **外部錄音介面／混音器／麥克風**（Windows WASAPI / macOS CoreAudio / Linux ALSA）。
   - 內建免虛擬線材的 **電腦系統音訊迴路**：macOS 14.2+ CoreAudio Process Tap、Windows WASAPI Loopback、Linux PipeWire / PulseAudio（`parec` / `pw-record`）。
   - 支援直接 **匯入本機影片／音訊檔**（`.mp4` / `.mov` / `.mkv` / `.webm` / `.mp3` / `.m4a` / `.wav`）進行即時管線測試。
5. **同 Wi-Fi 掃描 QR Code 加入即時字幕**
   - 內建單埠 HTTP + WebSocket 伺服器（預設埠號 `8765`），支援多網卡 IP 切換與觀眾手機免裝 App 掃碼觀看（雙語原語對照、兩階段草稿平滑更新、字體縮放與深淺色主題）。

---

## 開發與建置指南

> **最低工具需求**：**Native Shell (`nsh`) `0.11.1` 以上**（與 `nsh-core 0.11.1` 相容）、Rust stable、CMake。

### 前置環境

#### Windows（主要目標平台）
1. Windows 10 (1809+) 或 Windows 11
2. 安裝 [Rustup](https://rustup.rs/)（MSVC toolchain `stable-x86_64-pc-windows-msvc`）
3. 安裝 **Visual Studio Build Tools**（勾選「使用 C++ 的桌面開發」與 Windows SDK）、**CMake** 與 **Ninja**
4. 若啟用預設 Vulkan GPU 加速，請安裝 [LunarG Vulkan SDK](https://vulkan.lunarg.com/)（僅編譯機器需要，一般使用者的 Windows 電腦只需正常顯卡驅動即可執行）
5. 安裝 Native Shell CLI（`>= 0.11.1`）：
   ```powershell
   irm https://nsh.dev/install.ps1 | iex
   ```

#### macOS（本地開發與預覽）
1. macOS 14.2+（支援 CoreAudio Process Tap 系統音訊擷取）
2. 安裝 Xcode Command Line Tools、Rust、CMake 與 `nsh`（`>= 0.11.1`）

#### Linux（GTK4 · Ubuntu / Debian 與 Arch / Omarchy）
1. **安裝系統相依套件**：
   - **Ubuntu / Debian**：
     ```bash
     sudo apt-get update && sudo apt-get install -y \
       build-essential cmake pkg-config clang libclang-dev \
       libgtk-4-dev libwebkitgtk-6.0-dev libasound2-dev \
       libvulkan-dev spirv-headers glslang-dev glslc libssl-dev \
       ffmpeg pulseaudio-utils
     ```
   - **Arch Linux / Omarchy**：
     ```bash
     sudo pacman -S --needed \
       base-devel cmake pkgconf clang \
       gtk4 webkitgtk-6.0 alsa-lib \
       vulkan-headers spirv-headers glslang shaderc openssl \
       ffmpeg pipewire-pulse
     ```
     （註：`pipewire-pulse` 提供 `parec`，安裝後即可直接使用「擷取 Chrome 音訊」系統音訊迴路；未安裝時 UI 會自動隱藏該按鈕。）
2. **安裝 Native Shell CLI（`>= 0.11.1`）**：
   ```bash
   curl -fsSL https://nsh.dev/install.sh | sh
   nsh --version
   ```
3. **`sherpa-onnx` Linux 共享函式庫與 `$ORIGIN` rpath 說明**：
   - 專案已於 `.cargo/config.toml`（與 `ext/livecaption-native/.cargo/config.toml`）統一設定 Linux 目標的 `-C link-arg=-Wl,-rpath,$ORIGIN`，所有下游執行檔（`nsh describe`、打包成品 `LiveCaption`、本機測試與 benchmark）都會自動帶入 `RUNPATH [$ORIGIN]`。
   - `ext/livecaption-native/build.rs` 會於建置時自動將 `SHERPA_ONNX_LIB_DIR`（或自動下載的 `sherpa-onnx-prebuilt`）中的 `libsherpa-onnx*.so*` 與 `libonnxruntime*.so*` 複製到對應 profile 輸出目錄（如 `target/describe/`、`target/debug/`、`target/release/`），不須手動設定 `LD_LIBRARY_PATH` 即可執行 `nsh check`、`cargo test` 與 `nsh package --target linux`。
   - 若環境無法自動下載或欲共用固定目錄，可手動預載 `sherpa-onnx-v2.0.4-linux-x64-shared-lib.tar.bz2` 並設定：
     ```bash
     export SHERPA_ONNX_LIB_DIR=/path/to/sherpa-onnx-v2.0.4-linux-x64-shared-lib/lib
     ```
   - 打包 Linux 發行檔時，請直接執行 **`./scripts/package-linux.sh`**（內部會執行 `nsh package --target linux`，並自動將 `libsherpa-onnx*.so*` 與 `libonnxruntime*.so*` 一併包進 `.nsh/out/LiveCaption.tar.gz`，解壓即可直接執行，無須手動複製 `.so` 或設定 `LD_LIBRARY_PATH`）。
   - 亦支援點選「**路徑匯入**」直接貼上 `.wav` / `.mp4` / `.mp3` 絕對路徑（或於支援的桌面環境拖放至主視窗）開始辨識測試。

---

### 常用指令

```bash
# 型別與 Rust 編譯檢查
nsh check

# 開發模式啟動（Windows Win32 / macOS AppKit / Linux GTK4）
nsh run

# 執行 Rust 單元測試
cd ext/livecaption-native && cargo test --lib

# 打包獨立安裝版本
nsh package --target windows          # Windows (.exe + .zip)
./scripts/package-linux.sh            # Linux (GTK4 + 自動隨附 .so 的 .tar.gz)
nsh package --target macos --sign -   # macOS (.app)
```

---

## 建議模型組合（依硬體環境）

| 環境／聚會類型 | 建議 ASR | 建議翻譯 LLM | 備註 |
| :--- | :--- | :--- | :--- |
| **純 CPU 電腦 · 華語講道即時** | `Qwen3-ASR 0.6B` | `Qwen2.5-1.5B` | 8 核純 CPU 實測 RTF ≈ 0.4–0.6，跟得上即時 |
| **有獨顯 / Apple Silicon · 國台語講道** | `Breeze-ASR-26` 或 `Qwen3-ASR 1.7B` | `Qwen2.5-3B` | 台語與教會專詞校正最精準 |
| **台語為主 · 純 CPU 電腦** | `Breeze-ASR-26` | `純辨識` 或事後匯入音檔 | Breeze-26 在純 CPU 約 1.8x RTF，建議配 GPU 或離線轉錄 |

---

## 開源模型安裝方式

啟動程式後點選右上角 **「模型管理」**（或主畫面缺模型提醒卡的 **一鍵下載** 按鈕）即可自動下載所需開源模型，也可離線將檔案放進本機模型資料夾：

- **Windows 預設路徑**：`%LOCALAPPDATA%\LiveCaption\models\`
- **macOS 預設路徑**：`~/Library/Application Support/LiveCaption/models/`
- **Linux 預設路徑**：`~/.local/share/LiveCaption/models/`
- 亦可透過環境變數 `LIVECAPTION_MODELS_DIR` 自訂目錄。

---

## 活動現場使用檢查清單

1. **Windows 防火牆**：首次啟動時若跳出 Windows Defender 防火牆提示，請勾選「**私人網路**」並允許存取，確保同 Wi-Fi 手機能連到本機 `8765` 埠。
2. **開講前設定講道詞彙**：在右側「基督教講道校正模式」選擇對應宗派用語，並填入本日經文與牧長／教會專有名詞（建議 12 詞以內，按「套用」即時生效）。
3. **先測字幕同步**：下載大型模型前，可直接點選主畫面「**推播測試字幕**」，用手機掃描右側 QR Code 確認現場 Wi-Fi 沒有啟用 AP Isolation（用戶端隔離）。
4. **外部音源電平**：將混音器 Aux Out / Line-Out 接入錄音介面後，在右側選擇對應裝置並觀察左側電平條，讓講話時峰值落在綠色～黃色區間（避免爆紅失真）。
