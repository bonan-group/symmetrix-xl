# Security Policy

## Supported versions

Security fixes are applied to the latest release. Pre-release snapshots and
older releases are not maintained as separate security branches.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use GitHub's private
vulnerability reporting for the
[`bonan-group/symmetrix-xl`](https://github.com/bonan-group/symmetrix-xl/security/advisories/new)
repository. Include affected versions, reproduction steps, impact, and any
known mitigations.

The maintainers will acknowledge a report, assess its scope, and coordinate a
fix and disclosure. Please avoid sharing vulnerability details publicly until
a remediation or disclosure plan has been agreed.

## Trust boundaries

- **JIT artifact cache (`SYMMETRIX_JIT_CACHE`)**: runtime JIT compilation
  stores compiled shared libraries and GPU binaries under the cache directory.
  Keep the cache owner-private (never group- or world-writable); enabling
  `SYMMETRIX_JIT_TRUST_SHARED_CACHE=1` or `SYMMETRIX_JIT_PUBLISH=lock-fallback`
  explicitly relaxes cache trust or publication guarantees (see
  `docs/user/execution.md`).
- **PyTorch checkpoint conversion (`symmetrix_extract_mace`)**: exporting
  PyTorch `.model`/`.ckpt`/`.pt` files deserializes pickled objects. Only
  convert checkpoints from trusted sources; once exported to compact JSON,
  Symmetrix-XL inference parses JSON only and never executes pickled code.
