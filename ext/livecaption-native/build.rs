use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/macos_tap.m");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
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
}
