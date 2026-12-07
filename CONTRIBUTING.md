# Contributing to CardioDistill

Thank you for your interest in contributing to **CardioDistill**!

## Development Setup

```bash
git clone https://github.com/qqp666/CardioDistill.git
cd CardioDistill
python -m venv .venv
# Windows: .venv\Scripts\pip.exe install -e ".[dev]"
# Linux/macOS: source .venv/bin/activate && pip install -e ".[dev]"
```

If you modify files under `frontend/`, rebuild the production bundle before opening a pull request so zero-Node users continue to work out of the box:

```bash
npm --prefix frontend ci
npm --prefix frontend run build
```

## Running Verification

```bash
pytest tests/test_core.py tests/test_api.py -q
```

## Guidelines

- Keep all PTB-XL data splits strictly patient-disjoint (`strat_fold` 1–8 train, 9 val, 10 test).
- Ensure changes preserve the zero-dataset startup guarantee (`checkpoints/*.pt`, `demo_assets/cases.json`, and `frontend/dist/`).
- Preserve the non-clinical research disclaimer across all API responses, UI views, and exported reports.
