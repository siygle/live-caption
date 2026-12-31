use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/macos_tap.m");
    println!("cargo:rerun-if-env-changed=SHERPA_ONNX_LIB_DIR");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if target_os == "macos" {
        // 編譯 macOS 14.2+ CoreAudio Process Tap（直接擷取 Chrome / YouTube 等系統播放音訊，免虛擬驅動）
        #[cfg(target_os = "macos")]
        {
            cc::Build::new()
                .file("src/macos_tap.m")
                .flag("-fobjc-arc")
                .flag("-mmacosx-version-min=14.2")
                .compile("livecaption_macos_tap");
            println!("cargo:rustc-link-lib=framework=CoreAudio");
            println!("cargo:rustc-link-lib=framework=AudioToolbox");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }

        // macOS 上 `ggml-metal` 的 Objective-C `@available(...)` 會呼叫 `___isPlatformVersionAtLeast`，
        // Rust 連結時因 `-nodefaultlibs` 不會自動帶入 `libclang_rt.osx.a`，在此主動補上連結路徑。
        if let Ok(out) = Command::new("clang").arg("--print-resource-dir").output() {
            if out.status.success() {
                let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !dir.is_empty() {
                    println!("cargo:rustc-link-search=native={dir}/lib/darwin");
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }
    }

    if target_os == "linux" {
        // 1) 讓打包後的 Linux 執行檔自動從同層目錄載入隨附的 libsherpa-onnx*.so 與 libonnxruntime*.so
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");

        // 2) 若設定了 SHERPA_ONNX_LIB_DIR，一併寫入 rpath，讓本地 nsh check / cargo test / nsh run 免手動設 LD_LIBRARY_PATH
        if let Ok(lib_dir) = std::env::var("SHERPA_ONNX_LIB_DIR") {
            let p = PathBuf::from(&lib_dir);
            if p.is_dir() {
                println!("cargo:rustc-link-search=native={}", p.display());
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", p.display());
            }
        }

        // 3) 同時自動掃描 Cargo target/sherpa-onnx-prebuilt 快取目錄，省去手動指定路徑
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            for candidate in discover_linux_sherpa_lib_dirs(Path::new(&out_dir)) {
                println!("cargo:rustc-link-search=native={}", candidate.display());
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", candidate.display());
            }
        }
    }
}

fn discover_linux_sherpa_lib_dirs(out_dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for ancestor in out_dir.ancestors().take(6) {
        let prebuilt = ancestor.join("sherpa-onnx-prebuilt");
        if prebuilt.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&prebuilt) {
                for entry in entries.flatten() {
                    let lib = entry.path().join("lib");
                    if lib.join("libsherpa-onnx-c-api.so").is_file() {
                        found.push(lib);
                    }
                }
            }
        }
    }
    found
}
