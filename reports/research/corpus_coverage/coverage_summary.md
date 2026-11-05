# Corpus coverage

Scope: selected manifests and audited XML candidates. These counts describe conservative coverage entries, not a claim that every entry is a distinct composition.

| Composer | Coverage entries | Unresolved/conflicting identities | Feature evidence | Embedding evidence |
|---|---:|---:|---:|---:|
| Bach | 62 | 4 | 0 | 0 |
| Chopin | 34 | 3 | 8 | 8 |
| Mozart | 76 | 30 | 27 | 27 |

Consolidated 198 recorded work IDs into 172 entries.

Asset checks: `metadata_only`. Unknown means unobserved in the supplied tables, not absent on the HPC.

`work_coverage.csv` retains catalogue/movement, edition/checksum records, asset paths and evidence tables. `work_aliases.csv` maps original work IDs to coverage entries. `bundle_inventory.csv` retains bundle-level inventory separately; its totals are not assigned to works.

`alignment_gaps.csv` tracks the nine Chopin source pairs. Candidate work IDs are title-based discovery hints, not approved correspondence links. Upstream pilot results never certify existing HPC passages.

See `summary.json` for input checksums and evidence limitations.
