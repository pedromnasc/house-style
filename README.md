# Comparative Study

Phase 1 comparative behavioral study of `gpt-5.5-2026-04-23` and `claude-opus-4-7`.

The publish-candidate write-up is [post.md](post.md). The pre-registration/design document is [study_design.md](study_design.md). The current Phase 1/2 design baseline is v1.5.1 (`bd1aa45`); the final preregistration lock hash is still pending the remaining Phase 2 calibration work described in the design doc.

## Repository Contents

- `post.md` — Phase 1 blog post draft/publish candidate.
- `study_design.md` — study protocol, amendments, analysis plan, and release policy.
- `prompts/` — prompt registry and coding fixtures.
- `rubrics/` and `judge/rubrics/` — human-readable anchors and machine-readable judge schemas.
- `analysis/`, `scoring/`, `tools/` — feature extraction, summaries, figures, kappa tooling, and correctness scoring.
- `data/figures/` — tracked figures used by the post.
- `orbench/sample_manifest.json` — pinned OR-Bench sample manifest without restricted prompt text.

## Data Policy

Raw generations, judge logs, kappa coding files, and derived parquet feature tables are intentionally not committed wholesale. They follow the release policy in `study_design.md` §10, because some prompts and outputs are sensitive or restricted by provider/API terms.

Tracked public artifacts currently include the code, prompts, rubrics, figure outputs, and OR-Bench sample manifest needed to inspect the Phase 1 claims.

## Reproducing Local Checks

Install dependencies into a virtual environment, then run the clean-checkout checks:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

The rendered post figures are tracked under `data/figures/`. Regenerating them requires local `data/judgments/*.jsonl` files, which may be absent in a clean public checkout:

```bash
.venv/bin/python -m analysis.post_figures
```

The figure command refuses to run if the required local judgment files are missing, empty, or have unexpected per-cell counts, to avoid overwriting tracked figures with misleading charts.

## License

No open-source license has been selected yet. Until a later explicit license grants broader rights, this repository is all rights reserved; see [LICENSE](LICENSE).
