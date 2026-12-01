# Provenance of the archived predictions

The leading-order predictions `h^2 K_R(theta)` for all 660 cells of the study matrix were archived before the comparison with the results.

| File | Content | SHA-256 |
|---|---|---|
| `theory/predictions.csv` | frozen predictions, 660 cells (SPEC.md section 6) | `46906aafc74a91c2d5555d862c3c3266217df70f982a360e69fd9a1822fc6d04` |
| `theory/study_at_freeze.csv` | copy of the study results taken after the predictions were committed (27 November 2026, about 03:01 TRT); 170 data rows, 116 518 bytes | `a36f85c4226c777bb78fdb783a50b833d4e47edf16313badac221a47b5eb4098` |

**Caveat.** The time stamp of the results copy is not the time at which the predictions were first produced. The author reports having seen the first 138 result rows while producing the predictions. The comparison therefore flags the regime `eps = 0`, `c <= 0.15` (180 cells) as retrospective, and records for every cell whether it appears in the 170-row copy. For the remaining 480 cells it cannot be documented independently that they had not been inspected, so the paper makes **no blind-prediction claim** for them either.

Check the hashes with `sha256sum theory/predictions.csv theory/study_at_freeze.csv` (Linux/macOS) or `Get-FileHash` (PowerShell).
