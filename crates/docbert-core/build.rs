use std::{env, path::PathBuf, process::Command};

fn main() {
    const SOURCE: &str = "src/embedding/pack.cu";
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={SOURCE}");
    for var in ["NVCC", "CUDA_PATH", "NVCC_CCBIN"] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("CUDA_PATH").map(|p| PathBuf::from(p).join("bin/nvcc"))
        })
        .unwrap_or_else(|| PathBuf::from("nvcc"));
    let output =
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("pack.ptx");
    let status = Command::new(nvcc)
        .args([
            "--ptx",
            "--gpu-architecture=compute_80",
            "-O3",
            "--std=c++17",
            SOURCE,
            "-o",
        ])
        .arg(output)
        .status()
        .expect("CUDA builds require nvcc (set NVCC or CUDA_PATH)");
    assert!(status.success(), "compiling {SOURCE} failed");
}
