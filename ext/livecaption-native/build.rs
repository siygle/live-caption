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
        // 1) 搭配專案根目錄 .cargo/config.toml 的 `-Wl,-rpath,$ORIGIN`，
        //    同時於 build.rs 內為本 crate 自身測試目標補上 $ORIGIN rpath。
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");

        // 2) 收集所有可用的 sherpa-onnx Linux 共享函式庫目錄（SHERPA_ONNX_LIB_DIR 與 prebuilt 快取）
        let mut lib_dirs: Vec<PathBuf> = Vec::new();
        if let Ok(lib_dir) = std::env::var("SHERPA_ONNX_LIB_DIR") {
            let p = PathBuf::from(&lib_dir);
            if p.is_dir() {
                println!("cargo:rustc-link-search=native={}", p.display());
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", p.display());
                lib_dirs.push(p);
            }
        }

        if let Ok(out_dir_str) = std::env::var("OUT_DIR") {
            let out_dir = PathBuf::from(&out_dir_str);
            for candidate in discover_linux_sherpa_lib_dirs(&out_dir) {
                println!("cargo:rustc-link-search=native={}", candidate.display());
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", candidate.display());
                if !lib_dirs.contains(&candidate) {
                    lib_dirs.push(candidate);
                }
            }

            // 3) 將 libsherpa-onnx*.so* 與 libonnxruntime*.so* 複製到目前 profile 輸出目錄
            //    （如 target/describe/、target/debug/、target/release/），
            //    讓 nsh check (describe 執行檔)、cargo test 與本機執行皆可透過 $ORIGIN 直接載入，
            //    無須手動設定 LD_LIBRARY_PATH。
            if let Some(profile_dir) = resolve_profile_dir(&out_dir) {
                for src_dir in &lib_dirs {
                    copy_linux_runtime_sos(src_dir, &profile_dir);
                }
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

/// 兼容舊版（`<profile>/build/<pkg>-<hash>/out`）與新版 Cargo（`<profile>/build/<pkg>/<hash>/out`），
/// 往上尋找 `build` 目錄並取其父層，精準取得 `<target_dir>/<profile>`（如 `target/describe`、`target/debug`、`target/release`）。
fn resolve_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    for ancestor in out_dir.ancestors() {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some("build") {
            return ancestor.parent().map(Path::to_path_buf);
        }
    }
    out_dir.ancestors().nth(3).map(Path::to_path_buf)
}

fn copy_linux_runtime_sos(src_dir: &Path, dst_dir: &Path) {
    if !dst_dir.is_dir() || src_dir == dst_dir {
        return;
    }
    let Ok(entries) = std::fs::read_dir(src_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_runtime_so = (name.starts_with("libsherpa-onnx") || name.starts_with("libonnxruntime"))
            && name.contains(".so");
        if !is_runtime_so || !path.is_file() {
            continue;
        }
        let target = dst_dir.join(name);
        let needs_copy = match (std::fs::metadata(&path), std::fs::metadata(&target)) {
            (Ok(src_m), Ok(dst_m)) => src_m.len() != dst_m.len(),
            (Ok(_), Err(_)) => true,
            _ => false,
        };
        if needs_copy {
            let _ = std::fs::copy(&path, &target);
        }
    }
}
