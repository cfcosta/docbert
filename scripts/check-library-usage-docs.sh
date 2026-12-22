#!/usr/bin/env bash
set -euo pipefail

# docbert-core includes the guide under cfg(doctest). Let Cargo resolve
# artifacts so custom target directories and dependency layouts work too.
exec cargo test --locked -p docbert-core --doc
