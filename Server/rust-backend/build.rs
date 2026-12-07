use std::path::PathBuf;

fn main() {
    if target_os() != "windows" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib");
        if let Some(sherpa_lib_dir) = find_sherpa_onnx_lib_dir() {
            println!(
                "cargo:rustc-link-arg=-Wl,-rpath,{}",
                sherpa_lib_dir.display()
            );
        }
    }

    println!("cargo:rerun-if-changed=build.rs");
}

fn find_sherpa_onnx_lib_dir() -> Option<PathBuf> {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").ok()?);
    let target_dir = out_dir.ancestors().nth(4)?;
    let prebuilt_dir = target_dir.join("sherpa-onnx-prebuilt");
    let entries = std::fs::read_dir(&prebuilt_dir).ok()?;
    for entry in entries.flatten() {
        let lib_dir = entry.path().join("lib");
        if lib_dir.join("libsherpa-onnx-c-api.so").exists()
            || lib_dir.join("libsherpa-onnx-c-api.dylib").exists()
        {
            return Some(lib_dir);
        }
    }
    None
}

fn target_os() -> String {
    std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default()
}
