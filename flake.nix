{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # The toolchain and the package builder: Rust's own release
    # manifests, and a builder that keeps compiled dependencies in a
    # derivation of their own.
    rust-dev-tools = {
      url = "github:cfcosta/rust-dev-tools.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    nvidia-cutlass = {
      url = "github:NVIDIA/cutlass/7d49e6c7e2f8896c47f586706e67e1fb215529dc";
      flake = false;
    };
  };

  outputs =
    {
      nvidia-cutlass,
      nixpkgs,
      rust-dev-tools,
      treefmt-nix,
      ...
    }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      forEachSupportedSystem =
        f:
        nixpkgs.lib.genAttrs supportedSystems (
          system:
          f (
            let
              pkgs = import nixpkgs {
                inherit system;
                config.allowUnfree = true;
              };

              # Stable from rust-toolchain.toml, with rustfmt from a pinned
              # nightly: rustfmt.toml's import options are nightly-only.
              rdt = rust-dev-tools.setup pkgs {
                name = "docbert";
                rust = rust-dev-tools.version.fromToolchainFile ./rust-toolchain.toml // {
                  rustfmt = rust-dev-tools.version.fromToolchain "nightly" "2026-08-04";
                };
              };
              inherit (rdt) rust;

              # cudarc 0.19.10 rejects the default 13.5 toolkit. PTX 9.2
              # also works with the 595 driver on the validation GPU.
              cuda = pkgs.cudaPackages_13_2;
              cudaEnv = {
                CUDA_COMPUTE_CAP = "80";
                CUDA_PATH = "${cuda.cudatoolkit}";
                NVCC_CCBIN = "${cuda.backendStdenv.cc}/bin/c++";
              };
              cudaBuildInputs = [
                cuda.cuda_nvcc
                cuda.cudatoolkit
              ];

              formatter =
                (treefmt-nix.lib.evalModule pkgs {
                  projectRootFile = "flake.nix";

                  settings = {
                    allow-missing-formatter = true;
                    verbose = 0;

                    global.excludes = [ "*.lock" ];

                    formatter = {
                      nixfmt.options = [ "--strict" ];

                      rustfmt = {
                        package = rust;

                        options = [
                          "--config-path"
                          "${./rustfmt.toml}"
                        ];
                      };
                    };
                  };

                  programs = {
                    nixfmt.enable = true;
                    oxfmt.enable = true;
                    rustfmt = {
                      enable = true;
                      package = rust;
                    };
                    taplo.enable = true;
                  };
                }).config.build.wrapper;

              rustSrc = pkgs.lib.fileset.toSource {
                root = ./.;
                fileset = pkgs.lib.fileset.unions [
                  ./Cargo.toml
                  ./Cargo.lock
                  ./rust-toolchain.toml
                  ./rustfmt.toml
                  ./deny.toml
                  ./crates
                  ./tests
                ];
              };

              # Builds one workspace binary as a Nix package.
              #
              # Defaults are tuned to the binaries we ship today:
              # - `cargoPackage` defaults to the part of `name` before
              #   the first `-`, so `docbert`, `docbert-cuda`, and
              #   `docbert-metal` all build the same `docbert` workspace
              #   member with different feature flags.
              mkPackage =
                {
                  name,
                  cargoPackage ? builtins.head (pkgs.lib.splitString "-" name),
                  mainProgram ? cargoPackage,
                  shellCompletions ? cargoPackage == "docbert",
                  buildFeatures ? [ ],
                  buildInputs ? [ ],
                  nativeBuildInputs ? [ ],
                  extraEnv ? { },
                  extraPreBuild ? "",
                  crateOverrides ? { },
                }:
                let
                  completionsPostInstall = pkgs.lib.optionalString shellCompletions ''
                    mkdir -p $out/share/bash-completion/completions
                    mkdir -p $out/share/zsh/site-functions
                    mkdir -p $out/share/fish/vendor_completions.d

                    $out/bin/${mainProgram} completions bash > $out/share/bash-completion/completions/${mainProgram}
                    $out/bin/${mainProgram} completions zsh > $out/share/zsh/site-functions/_${mainProgram}
                    $out/bin/${mainProgram} completions fish > $out/share/fish/vendor_completions.d/${mainProgram}.fish
                  '';
                in
                rdt.buildRustPackage {
                  inherit
                    name
                    buildFeatures
                    buildInputs
                    nativeBuildInputs
                    ;
                  pname = cargoPackage;
                  inherit ((builtins.fromTOML (builtins.readFile ./crates/${cargoPackage}/Cargo.toml)).package)
                    version
                    ;
                  src = rustSrc;
                  cargoPackages = [ cargoPackage ];
                  doCheck = false;
                  env = extraEnv;
                  meta.mainProgram = mainProgram;
                  preBuild = extraPreBuild;
                  postInstall = completionsPostInstall;
                  inherit crateOverrides;
                  # rust-dev-tools remaps the toolchain's paths in panic
                  # locations and debug info; fail the build if a reference
                  # survives anyway, since it would pull the toolchain into
                  # the closure (~2 GiB per `*-cuda` output).
                  disallowedReferences = [ rust ];
                };

              # Extended `callPackage` so each crate's `default.nix`
              # can take `mkPackage` as a function argument.
              callPackage = pkgs.lib.callPackageWith (pkgs // { inherit mkPackage; });
            in
            {
              inherit
                callPackage
                cuda
                cudaBuildInputs
                cudaEnv
                formatter
                pkgs
                rust
                system
                ;
            }
          )
        );
    in
    {
      packages = forEachSupportedSystem (
        {
          callPackage,
          cuda,
          cudaBuildInputs,
          cudaEnv,
          pkgs,
          ...
        }:
        let
          cudaNativeBuildInputs = [
            cuda.cuda_nvcc
            pkgs.autoAddDriverRunpath
          ];
          # cudaforge fetches NVIDIA/cutlass via git at build time.
          # Pre-stage a sandbox-resident copy with a stubbed `.git` so
          # the build doesn't need network and `git rev-parse HEAD`
          # returns the pinned commit. Shared between every
          # `*-cuda` output that pulls candle-flash-attn.
          cudaforgeEnv = cudaEnv // {
            CUDAFORGE_HOME = "/tmp/cudaforge-cache";
          };
          # The registry crates whose build scripts compile CUDA, each
          # built in a derivation of its own.
          cudaCrateOverrides =
            let
              cuda = _: {
                nativeBuildInputs = cudaNativeBuildInputs ++ [ pkgs.git ];
                buildInputs = cudaBuildInputs;
                env = cudaforgeEnv;
                preBuild = cudaforgePreBuild;
              };
            in
            {
              candle-flash-attn = cuda;
              candle-kernels = cuda;
              cudarc = cuda;
            };
          cudaforgePreBuild = ''
            # cudaforge sizes its pool from the host, bypassing --cores.
            # Let a smaller per-build budget cap concurrent nvcc processes.
            if (( NIX_BUILD_CORES > 0 && NIX_BUILD_CORES * 2 < $(nproc) )); then
              export CUDAFORGE_THREADS="$NIX_BUILD_CORES"
            fi
            dest=$CUDAFORGE_HOME/git/checkouts/cutlass-7d49e6c7e2f8896c
            mkdir -p $CUDAFORGE_HOME/git/checkouts
            cp -r ${nvidia-cutlass} $dest
            chmod -R u+w $dest

            # Stub a minimal .git dir so cudaforge's `git rev-parse HEAD`
            # returns the expected commit hash and skips any network fetch.
            mkdir -p $dest/.git/objects $dest/.git/refs
            echo "7d49e6c7e2f8896c47f586706e67e1fb215529dc" > $dest/.git/HEAD
          '';

          # Each crate's `default.nix` returns a function that takes
          # variant args (name, buildFeatures, …) and produces the
          # final derivation; partial-applying it once per crate here
          # keeps the variant call sites short.
          docbert = callPackage ./crates/docbert;
        in
        {
          default = docbert { };

          docbert = docbert { };

          docbert-cuda = docbert {
            name = "docbert-cuda";
            buildFeatures = [ "cuda" ];
            nativeBuildInputs = cudaNativeBuildInputs ++ [ pkgs.git ];
            buildInputs = cudaBuildInputs;
            extraEnv = cudaforgeEnv;
            extraPreBuild = cudaforgePreBuild;
            crateOverrides = cudaCrateOverrides;
          };

          docbert-metal = docbert {
            name = "docbert-metal";
            buildFeatures = [ "metal" ];
          };
        }
      );

      formatter = forEachSupportedSystem ({ formatter, ... }: formatter);

      devShells = forEachSupportedSystem (
        {
          cudaBuildInputs,
          cudaEnv,
          pkgs,
          rust,
          formatter,
          ...
        }:
        {
          default = pkgs.mkShell (
            {
              name = "docbert";

              buildInputs =
                with pkgs;
                [
                  formatter
                  rust

                  bacon
                  cargo-deny
                  cargo-mutants
                  cargo-nextest
                  uv
                ]
                ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux cudaBuildInputs;
            }
            // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux (
              cudaEnv
              // {
                shellHook = ''
                  if [ -d /run/opengl-driver/lib ]; then
                    export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                  fi
                '';
              }
            )
          );
        }
      );
    };
}
