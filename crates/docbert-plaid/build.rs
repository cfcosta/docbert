use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let sources = [
        "src/kmeans/assign.cu",
        "src/codec/pack.cu",
        "src/search/decode.cu",
        "src/search/maxsim.cu",
    ];
    for source in sources {
        println!("cargo::rerun-if-changed={source}");
    }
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
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for source in sources {
        let target = out
            .join(PathBuf::from(source).file_name().unwrap())
            .with_extension("ptx");
        let status = Command::new(&nvcc)
            .args([
                "--ptx",
                "--gpu-architecture=compute_80",
                "-O3",
                "--std=c++17",
                source,
                "-o",
            ])
            .arg(target)
            .status()
            .expect("CUDA builds require nvcc (set NVCC or CUDA_PATH)");
        assert!(status.success(), "compiling {source} failed");
    }
}
