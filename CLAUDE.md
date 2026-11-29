# ShortForge — notes for Claude

- Python package in `src/shortforge`; config in `config/`; job data in `data/` (gitignored).
- Stage contracts are Pydantic models in `src/shortforge/models.py`. Keep the planner/renderer split: editorial decisions go in `planner.py` and are recorded in `EditPlan.rationale`; `render.py` only executes a plan.
- Every skill integration goes through `src/shortforge/skills/registry.py` (`STAGE_CONTRACTS`, `run_skill_command`). Builtins must keep working when a skill is absent.
- Never hardcode trend assumptions in code. They belong in TrendSignals with an expiry (`config/trends/`, `data/trends/`, or the http provider).
- Tests: `pytest -q` (no Whisper model needed). Use the `shortforge` project skill for operating the pipeline.
