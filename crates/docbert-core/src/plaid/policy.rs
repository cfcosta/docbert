//! The scoring decision is independent of transient VRAM availability.

use super::{Error, Result};

#[derive(Clone, Copy)]
enum Mode {
    Auto,
    Shortlist,
    Exhaustive,
}

#[derive(Clone, Copy)]
pub(super) struct SearchPolicy {
    mode: Mode,
    pub(super) budget: usize,
}

#[derive(Debug, PartialEq)]
pub(super) struct SearchPlan {
    pub(super) exhaustive: bool,
    pub(super) cache_bytes: Option<usize>,
}

impl SearchPolicy {
    pub(super) fn from_env() -> Result<Self> {
        let mode = std::env::var_os("DOCBERT_PLAID_SEARCH")
            .unwrap_or_else(|| "auto".into());
        let mib = std::env::var_os("DOCBERT_PLAID_CACHE_MIB")
            .unwrap_or_else(|| "512".into());
        Self::parse(&mode.to_string_lossy(), &mib.to_string_lossy())
    }

    pub(super) fn parse(mode: &str, mib: &str) -> Result<Self> {
        let mode = match mode {
            "auto" => Mode::Auto,
            "shortlist" => Mode::Shortlist,
            "exhaustive" => Mode::Exhaustive,
            _ => return Err(Error::Config(
                "DOCBERT_PLAID_SEARCH must be auto, shortlist or exhaustive"
                    .into(),
            )),
        };
        let budget = mib
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .ok_or_else(|| {
                Error::Config("DOCBERT_PLAID_CACHE_MIB must be a nonnegative integer in MiB".into())
            })?;
        Ok(Self { mode, budget })
    }

    pub(super) fn plan(
        self,
        tokens: usize,
        dim: usize,
        docs: usize,
        cuda: bool,
    ) -> SearchPlan {
        // Each normalized component occupies four bytes. A document
        // needs one offset and at most one extra offset at a boundary.
        let bytes = tokens
            .saturating_mul(dim)
            .saturating_mul(4)
            .saturating_add(docs.saturating_mul(8));
        let cache_bytes = (cuda
            && !matches!(self.mode, Mode::Shortlist)
            && bytes > 0
            && bytes <= self.budget)
            .then_some(bytes);
        SearchPlan {
            exhaustive: cache_bytes.is_some()
                || matches!(self.mode, Mode::Exhaustive),
            cache_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn device_and_size_affect_auto_but_never_override_explicit_modes() {
        let size = 5 * 2 * 4 + 3 * 8;
        for cuda in [false, true] {
            for budget in [0, size - 1, size] {
                for mode in ["auto", "shortlist", "exhaustive"] {
                    let mut policy = SearchPolicy::parse(mode, "512").unwrap();
                    assert_eq!(policy.budget, 512 << 20);
                    policy.budget = budget;
                    let plan = policy.plan(5, 2, 3, cuda);
                    let fits = cuda && budget >= size;
                    assert_eq!(
                        plan.exhaustive,
                        mode == "exhaustive" || (mode == "auto" && fits)
                    );
                    assert_eq!(
                        plan.cache_bytes,
                        (mode != "shortlist" && fits).then_some(size)
                    );
                }
            }
        }
    }

    #[test]
    fn reject_typos_and_overflow() {
        assert!(SearchPolicy::parse("all", "512").is_err());
        for invalid in ["", "-1", "1.5", "1MiB", &usize::MAX.to_string()] {
            assert!(SearchPolicy::parse("auto", invalid).is_err());
        }
    }
}
