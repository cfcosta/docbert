use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/kmeans/assign.cu");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-env-changed=NVCC");
    println!("cargo::rerun-if-env-changed=NVCC_CCBIN");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("CUDA_PATH").map(|p| PathBuf::from(p).join("bin/nvcc"))
        })
        .unwrap_or_else(|| PathBuf::from("nvcc"));
    let target =
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("assign.ptx");
    let status = Command::new(nvcc)
        .args([
            "--ptx",
            "--gpu-architecture=compute_80",
            "-O3",
            "--std=c++17",
            "src/kmeans/assign.cu",
            "-o",
        ])
        .arg(target)
        .status()
        .expect("CUDA builds require nvcc (set NVCC or CUDA_PATH)");
    assert!(
        status.success(),
        "compiling PLAID centroid assignment failed"
    );
}
