# CLAUDE.md

Monorepo of the M.Sc. thesis "Hybrid neural-network ODE models for PK/PD"
(supervisor Matthias König). Every top-level directory is a module: a
self-contained Python package with its own `pyproject.toml`, `uv.lock`,
`tests/`, `CLAUDE.md` and a CI workflow `.github/workflows/<module>.yml` that
runs with `working-directory: <module>` and only on changes under it. Run the
commands of a module from its directory.

- `sbml2jax/`: SBML to JAX converter and the roadrunner / SBML test suite
  verification (work package 1), see `sbml2jax/CLAUDE.md`.
- `hybridode/`: neural networks in the mechanistic model, data generation and
  training (work package 2), see `hybridode/CLAUDE.md`. Its source follows the
  data and the three parts of a model: `data/`, then `setup/` (configuration,
  building blocks, variants, the saved model), `tuning/` (loss, training, the
  fit of the mechanistic baseline in `tuning/fitting/`, choice of the setting)
  and `evaluation/` (the final assessment on the test patients); `reporting/`
  sits on top. The configuration is flat in `hybridode/configs/`.
- `docs/`: the documentation site, not a module: pages in `docs/content/`,
  `zensical.toml` and the build tools (`pyproject.toml`, `uv.lock`); run
  `uv sync`, `sh walkthroughs.sh` (pages from the walk-through notebooks of
  the modules), `uv run python chapters.py` (methodology chapters, placeholders
  where they are missing) and `uv run zensical build --strict` from `docs/`.
  `docs/results/` holds the results which `publish_results.py` takes over from
  finished reports; never edit them by hand.

The hybrid variants F to I are part of `hybridode/`. Only a work package of its
own outside of it (the PEtab SciML export, if it becomes a package) goes into a
new top-level directory; it depends on the other modules as packages, not by
importing their files.
`local/` is ignored by git in whole and holds everything which is not part of
the repository: `local/reports/<date>/` the status reports for the supervisor
(markdown, Word, PDF), `local/thesis-docs/` the personal documentation of the
thesis, `local/models/` local copies of model repositories and
`local/tools/` local helpers. Never commit any of it or put it into `docs/`.
`.pre-commit-config.yaml` at the root serves all modules; ruff uses the
`.ruff.toml` of each module.
Development runs on a personal fork (`origin`) of `matthiaskoenig/neural-ode`;
keep branches synced with `upstream` and never push directly to `upstream`.
