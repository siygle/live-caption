# LiveCaption — 即時國台語語音翻譯字幕系統（Native Shell TSX + Rust）

使用 **Longbridge Native Shell (`nsh`)** 打造的真原生桌面應用程式（Windows 為 **Win32 + Direct2D / DirectWrite**，macOS 為 **AppKit**），整合全開源、**零外部服務依賴**的本機即時語音辨識（ASR）與台語 ⇄ 華語即時翻譯引擎，並內建同 Wi-Fi 區網 **QR Code 觀眾即時字幕網頁**。

---

## 核心特色

1. **真原生桌面介面（Native Shell TSX + Rust `nshm`）**
   - UI 以 TSX 撰寫，具備明確 hover / active 觸覺按壓回饋與即時 Toast 狀態提示；底層音訊擷取、AI 推論、繁體轉換、QR Code 編碼與 HTTP/WebSocket 字幕廣播全部以 Rust 編譯進單一原生模組（`ext/livecaption-native`）。
2. **零外部依賴的開源 AI 管線**
   - **VAD（語音端點偵測）**：內嵌 `sherpa-onnx`（**Silero VAD** ONNX，未下載模型前自動啟用內建自適應能量 VAD）。
   - **四款開源語音辨識（ASR）模型一鍵切換**：內嵌 `sherpa-onnx`，原生支援：
     - **聯發科 `Breeze-ASR-26` (INT8 ONNX)**：Apache 2.0，專為台灣台語與國台語夾雜特調
     - **阿里 `Qwen3-ASR 0.6B` (INT8 ONNX)**：輕量快速（~980 MB），支援華語＋閩南語（台語）＋多語言
     - **阿里 `Qwen3-ASR 1.7B` (INT8 ONNX)**：高精準度（~2.4 GB），支援華語＋閩南語（台語）＋多語言
     - **聯發科 `Breeze-ASR-25` (INT8 ONNX)**：台灣華語／中英夾雜演講專用
   - **即時翻譯層（零 Ollama / 零 Python）**：直接於 Rust 進程內連結 **`llama-cpp-2` (`llama.cpp`)**，載入量化 GGUF 模型（支援切換 **`Qwen2.5-3B-Instruct`** 與純 CPU 筆電專用 **`Qwen2.5-1.5B-Instruct`**），在主控端即時切換目標語言：
     - **華語（繁體中文）**：將台語／國台語夾雜轉譯為自然流暢的台灣繁體華語
     - **台語（台文漢字）**：將華語／國台語夾雜轉譯為教育部推薦台語漢字
     - **純辨識（原語直出）**：跳過翻譯層，延遲最低
   - **強制台灣繁體中文輸出**：內嵌純 Rust `zhconv`（無外部依賴），所有 ASR 原語與譯文皆自動轉換為台灣繁體中文並修正台灣常用詞彙。
3. **跨顯卡與 CPU 自動偵測＋安全降級**
   - **Windows**：ASR 自動依序嘗試 `CUDA → DirectML → CPU`；翻譯引擎預設編譯 **Vulkan**（單一執行檔同時支援 **NVIDIA / AMD / Intel GPU**，不強求安裝 CUDA Toolkit），無顯卡自動無痛降級 CPU（亦可選配 `--features cuda`）。
   - **macOS**：INT8 ONNX ASR 由 Apple Silicon 多執行緒 CPU 穩定加速；翻譯引擎自動啟用 **Metal**，失敗自動降級 CPU。
4. **外部音源、系統／Chrome 影片迴路與媒體檔測試**
   - 支援 **外部錄音介面／混音器／麥克風**（Windows WASAPI / macOS CoreAudio）。
   - 內建免虛擬線材的 **電腦系統音訊迴路**（macOS 14.2+ CoreAudio Process Tap / Windows WASAPI Loopback），可直接播放 Chrome / YouTube 台語影片即時實測。
   - 支援直接 **匯入本機影片／音訊檔**（`.mp4` / `.mov` / `.mkv` / `.webm` / `.mp3` / `.m4a` / `.wav`）進行即時管線測試。
5. **同 Wi-Fi 掃描 QR Code 加入即時字幕**
   - 內建單埠 HTTP + WebSocket 伺服器（預設埠號 `8765`），自動偵測本機 Wi-Fi IPv4 位址（支援多網卡一鍵切換）。
   - 觀眾手機連上同一個 Wi-Fi 後掃描畫面右側原生 `<Canvas>` QR Code，免裝 App 直接觀看即時字幕，支援字體縮放、深淺色模式與雙語原語對照。

---

## 開發與建置指南

### 前置環境

#### Windows（主要目標平台）
1. Windows 10 (1809+) 或 Windows 11
2. 安裝 [Rustup](https://rustup.rs/)（MSVC toolchain `stable-x86_64-pc-windows-msvc`）
3. 安裝 **Visual Studio Build Tools**（勾選「使用 C++ 的桌面開發」與 Windows SDK）與 **CMake**
4. 若啟用預設 Vulkan GPU 加速，請安裝 [LunarG Vulkan SDK](https://vulkan.lunarg.com/)（僅編譯機器需要，一般使用者的 Windows 電腦只需正常顯卡驅動即可執行）
5. 安裝 Native Shell CLI：
   ```powershell
   irm https://nsh.dev/install.ps1 | iex
   ```

#### macOS（本地開發與預覽）
1. macOS 14.2+（支援 CoreAudio Process Tap 系統音訊擷取）
2. 安裝 Xcode Command Line Tools、Rust、CMake 與 `nsh`

---

### 常用指令

```bash
# 型別與 Rust 編譯檢查
nsh check

# 開發模式啟動（Windows 原生 Win32/Direct2D，macOS 原生 AppKit）
nsh run

# 執行 Rust 單元測試
cd ext/livecaption-native && cargo test

# 打包獨立安裝版本
nsh package --target windows          # Windows (.exe + .zip)
nsh package --target macos --sign -   # macOS (.app)
```

---

## 開源模型安裝方式

啟動程式後點選右上角 **「模型管理」**（或主畫面缺模型提醒卡的 **一鍵下載** 按鈕）即可自動下載所需開源模型，也可離線將檔案放進本機模型資料夾：

- **Windows 預設路徑**：`%LOCALAPPDATA%\LiveCaption\models\`
- **macOS 預設路徑**：`~/Library/Application Support/LiveCaption/models/`
- 亦可透過環境變數 `LIVECAPTION_MODELS_DIR` 自訂目錄。

---

## 活動現場使用檢查清單

1. **Windows 防火牆**：首次啟動時若跳出 Windows Defender 防火牆提示，請勾選「**私人網路**」並允許存取，確保同 Wi-Fi 手機能連到本機 `8765` 埠。
2. **先測字幕同步**：下載大型模型前，可直接點選主畫面「**推播測試字幕**」，用手機掃描右側 QR Code 確認現場 Wi-Fi 沒有啟用 AP Isolation（用戶端隔離）。
3. **外部音源電平**：將混音器 Aux Out / Line-Out 接入錄音介面後，在右側選擇對應裝置並觀察左側電平條，讓講話時峰值落在綠色～黃色區間（避免爆紅失真）。
