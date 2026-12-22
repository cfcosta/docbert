# Builds the `docbert` binary (or one of its accelerated variants).
#
# Defaults to a plain CPU build; pass `name` plus the relevant
# `buildFeatures` / `buildInputs` / `extraEnv` / `extraPreBuild` from
# the call site to opt into `cuda` / `metal` / etc. `cargoPackage`
# defaults to `"docbert"` because `mkPackage` derives it from the
# part of `name` before any `-` (so `docbert-cuda` still maps to the
# right workspace member).
{
  mkPackage,
  name ? "docbert",
  buildFeatures ? [ ],
  buildInputs ? [ ],
  nativeBuildInputs ? [ ],
  extraEnv ? { },
  extraPreBuild ? "",
  crateOverrides ? { },
}:

mkPackage {
  inherit
    name
    buildFeatures
    buildInputs
    nativeBuildInputs
    extraEnv
    extraPreBuild
    crateOverrides
    ;
}
