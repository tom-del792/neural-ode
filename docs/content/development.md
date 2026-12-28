# Contributing

The repository is [matthiaskoenig/neural-ode](https://github.com/matthiaskoenig/neural-ode). Changes go through pull requests against `main`.

## Layout

The repository is a monorepo. Every top-level directory is a module: a self-contained Python package with its own `pyproject.toml`, `uv.lock`, `tests/`, `CLAUDE.md` and a CI workflow `.github/workflows/<module>.yml`, which runs with `working-directory: <module>` and only on changes under it. Run the commands of a module from its directory. The hybrid variants F to I are part of `hybridode/`. Only a work package of its own outside of it, such as the PEtab SciML export if it becomes a package, goes into a new top-level directory; it depends on the other modules as packages, not by importing their files.

```text
.
├── sbml2jax/            # work package 1, see sbml2jax/CLAUDE.md
├── hybridode/              # work package 2, see hybridode/CLAUDE.md
├── docs/                # this documentation, see below
│   ├── content/         # the pages
│   ├── results/         # published results, included by the pages
│   ├── tests/           # tests of the build scripts
│   ├── zensical.toml    # configuration of the site
│   └── pyproject.toml   # the tools which build the site (not a package)
└── .pre-commit-config.yaml
```

## Checks of sbml2jax

```bash
cd sbml2jax
uv sync --extra dev
uv run pre-commit install

uv run pytest                                  # unit tests and the pinned models against roadrunner
tox r -e ruff                                  # lint and format check
tox r -e testsuite                            # no regressions against testsuite/results.json
```

Code style: [ruff](https://docs.astral.sh/ruff/) with the `.ruff.toml` of the module, Google style docstrings on modules, classes and functions; they are the [API reference](api/index.md).

## Checks of hybridode

```bash
cd hybridode
uv sync --extra dev

uv run pytest                                  # unit tests, a few minutes
tox r -e ruff                                  # lint and format check
```

The tests check that the software works, not how well a model does: they train for a few steps on a few patients of the small model `docs/content/examples/absorption.xml` and of the Lotka-Volterra model. Tests which need a finished run get a copy of one which `tests/conftest.py` makes once; that run of variant B is the only one, with a short run of variant C, which has to learn its data. Figures are drawn but only rendered in the tests which look at them. The real trainings and their reports are runs of their own and never part of the tests or of the CI.

| file or folder | checks |
| --- | --- |
| `tests/test_architecture.py` | the five packages in one direction (`data/`, then `setup/`, then `tuning/` and `evaluation/` which never import each other, then `reporting/` on top), the layers inside `setup/`, and that `tuning/`, `evaluation/` and `reporting/` never name a variant but ask the registry; the tests have the folders of the package and every variant its own test file; the package imports and double precision is enabled through `sbml2jax` |
| `tests/test_cli.py` | the command line: `generate`, `train` and `evaluate` with the variants, and the arguments it refuses |
| `tests/test_walkthrough.py` | the notebooks of `notebooks/`, without running them: they are committed without outputs, their `parameters` cell and their headings are the agreed ones, every code cell parses, and every name they take from the package exists |
| `tests/data/` | the data files of `configs/` are read, a wrong or missing value is a `ConfigError`, and the hash of a dataset changes with the data settings only; sampled patients are within their bounds and reproducible; the batched synthetic data equal the simulation of each patient on its own; noise, split by patient, saving and loading; the data of a fit; the clinical study data (the join of measurements and groups, the split by study stratified by condition); the three systems in `test_systems.py`: absorption, Lotka-Volterra against the ODE solved by scipy, and the ids of `configs/apixaban.toml` in the pinned model |
| `tests/setup/` | the network file with the options of the training and their defaults (`loss`, `weight_decay`, `seed`, `warmup`, `select`, `noise`, weights, `output_scale`); the folders of a run and loading it back |
| `tests/setup/blocks/` | the building blocks: the multilayer perceptron and the scaling, the solver `integrate` on problems with a known solution and its gradient, the initial value of a trajectory, which `SyntheticData` decides and never the variant, and the error formulas (RMSE, MAE, fold errors, coverage, skill) against hand-computed values |
| `tests/setup/variants/` | one file per variant, `test_<variant>.py`, on the small test model: variant A as a variant of the registry, the SimpleNN-Proxy, the Spline-Proxy, the NeuralODE-Proxy and the LatentODE-Proxy (the variant switch, the prediction, its gradient, a run and its files) |
| `tests/tuning/` | the losses, the optimization, the saved weights and the diagnosis of a run; the roles of a study and the Sobol sampler (reproducible, a larger budget extends a smaller one); studies of the variants B, D and E with a few trials (the files of each trial, the failures by class, solver steps and self-consistency, repetition over seeds, the figures and the launch record); a round and the setting it hands on, the chain of rounds and the learning curve |
| `tests/tuning/fitting/` | the fit of variant A: the objective, the multistart, the profiles, the Fisher information and the recovery of the parameters, the stages of a fit, the fit strategies and the model validation which decides on them, and the run on Lotka-Volterra |
| `tests/evaluation/` | the evaluation protocol; AUC, Cmax and tmax; the error model recovered from known noise, AIC and BIC from their formulas, the summary over seeds, the evaluation of a run and of variant A; the goodness of fit against the apixaban fit; the error between the sampling times and beyond the window; the measures of an oscillation; the solver checks (counted evaluations, a tenth of the tolerances, the swap of the solver); the mass balance, the violations and the speed of a proxy; predictive intervals and their scores; the figures |
| `tests/reporting/` | the Single-Variant Report, the Cross-Variant Comparison and the PDF: every report is a folder named by time, variant and system and is never overwritten, `report.md` and `report.json` hold the tuning and the evaluation, the figures lie in that folder, are linked and stand under the heading of their evaluation family, `report.pdf` is written where a browser can print it, a demonstration never enters a comparison, the reports folder of the module is ignored by git |

The tests lie in the folders of the package they test. All of them but the apixaban case of `tests/data/test_systems.py` run without a network connection on `docs/content/examples/absorption.xml`, with the generated files in a temporary directory.

## Documentation

The documentation lives in `docs/`: the pages in `docs/content/`, the configuration `docs/zensical.toml` and the tools in `docs/pyproject.toml` with their `uv.lock`. It is built with [zensical](https://zensical.org); the API reference is rendered from the docstrings by [mkdocstrings](https://mkdocstrings.github.io/python/), which reads the sources statically. A module appears there by a line `::: <module>` on a page of `docs/content/api/`; `docs/tests/test_api_reference.py` fails for a module without one and for a line without its module. From `docs/`:

```bash
uv sync                              # zensical and mkdocstrings
uv run zensical serve                # live preview on http://localhost:8000
sh walkthroughs.sh                   # the walk-through pages, from the notebooks of the modules
uv run python chapters.py            # the pages of the methodology chapters
uv run python -m unittest discover tests   # tests of the build scripts and of the API reference
uv run zensical build --strict       # the site in docs/site/, a broken link fails
```

The methodology chapters of the thesis are not part of the repository yet. `chapters.py` writes a placeholder for each of them to `docs/content/methodology/`, which is generated and not committed, so the navigation and the links work. A link to a chapter names the page only, never a heading, because a placeholder has none.

## Published results

The build of the documentation trains nothing. The numbers on the pages of the [models](models/index.md#results) are taken over from finished reports of `hybridode/.reports/`, each named explicitly:

```bash
uv run python publish_results.py ../hybridode/.reports/<time>--<variant>--<system>
uv run python publish_results.py ../hybridode/.reports/<time>--comparison--<system>
```

This writes `docs/results/<system>--<regime>--<variant or comparison>.md`, with the commit, the hash of the dataset, the data regime, the seeds and the spent tuning budget, and the key figures below `docs/content/images/results/`. It then writes the six files anew which the pages include, `docs/results/comparisons.md` and `docs/results/<variant>.md`: they have a tab for every system and data regime with a published result, and a short note where there is none. All of them are committed. To take a result back, delete its file and its figures and run the script without a report.

A report whose status is `demonstration` or `less_tuned` is refused, and so is a comparison which contains one. `--allow-demonstration` writes it as a technical example with a warning, to a file `demonstration--...` of its own, which no page takes up. A figure above 2000 KB, the limit of the pre-commit hook, is refused as well; `--figures` chooses which ones are taken.

## Walk-throughs

Every module has a walk-through: a notebook in `<module>/notebooks/` which follows an example from the input to the output, step by step, with the code of each step. The example is chosen in its cell tagged `parameters`: a model of `sbml2jax/examples/models/models.toml` or the id of an SBML test suite case, or a case of `hybridode/configs/`; nothing in the notebook is specific to it. It is the only source of the walk-through page of its module: `docs/walkthroughs.sh` writes its text and code as a page (`docs/content/sbml2jax/walkthrough.md`, `docs/content/models/walkthrough-b-simple-nn.md`) and executes nothing; the pages are generated and not committed.

The test `tests/test_walkthrough.py` of the module checks every notebook without running it: no outputs, the agreed parameters, code which parses, and imports and names of the package which exist, so a renamed function fails the checks of the module. To run the notebooks themselves with a tiny budget, which takes minutes each, set a variable:

```bash
HYBRIDODE_WALKTHROUGHS=1 uv run pytest tests/test_walkthrough.py    # in hybridode/
SBML2JAX_WALKTHROUGHS=1 uv run pytest tests/test_walkthrough.py     # in sbml2jax/
```

| notebook | page |
| --- | --- |
| `sbml2jax/notebooks/walkthrough.ipynb` | [Walk-through](sbml2jax/walkthrough.md) |
| `hybridode/notebooks/walkthrough_a_mechanistic.ipynb` | [Walk-through of the mechanistic model](models/walkthrough-a-mechanistic.md) |
| `hybridode/notebooks/walkthrough_b_simple_nn.ipynb` | [Walk-through of the SimpleNN-Proxy](models/walkthrough-b-simple-nn.md) |
| `hybridode/notebooks/walkthrough_c_spline.ipynb` | [Walk-through of the spline variant](models/walkthrough-c-spline.md) |
| `hybridode/notebooks/walkthrough_d_neural_ode.ipynb` | [Walk-through of the NeuralODE-Proxy](models/walkthrough-d-neural-ode.md) |
| `hybridode/notebooks/walkthrough_e_latent_ode.ipynb` | [Walk-through of the LatentODE-Proxy](models/walkthrough-e-latent-ode.md) |
| `hybridode/notebooks/walkthrough_model_comparison.ipynb` | [Walk-through of the model comparison](models/walkthrough-model-comparison.md) |

Notebooks are committed without outputs. `hybridode/notebooks/walkthrough_a_studydataexploration.ipynb`, the exploration of the clinical study data of variant A, is no page: it needs a local copy of the study data. A later hybrid variant gets its own notebook, `walkthrough_<variant>.ipynb`, and a line in `docs/walkthroughs.sh` and in `tests/test_walkthrough.py`.

Some pages show files of the repository, included with `--8<--` (pymdownx.snippets), so they cannot go out of date:

| page | included file | regenerated by |
| --- | --- | --- |
| [SBML test suite](sbml2jax/testsuite.md) | `sbml2jax/docs/testsuite.md` | `sbml2jax-testsuite run` or `report` |
| [Conversion issues](sbml2jax/conversion-issues.md) | `sbml2jax/docs/conversion-issues.md` | edited by hand |
| [Home](index.md#a-first-simulation) | `sbml2jax/examples/first_simulation.py`, figure `docs/content/images/first-simulation.png` | `uv run python examples/first_simulation.py ../docs/content/images/first-simulation.png` in `sbml2jax/` |
| [Generated module](sbml2jax/generated-module.md) | `docs/content/examples/absorption.py` | `uv run sbml2jax ../docs/content/examples/absorption.xml -o ../docs/content/examples/absorption.py` in `sbml2jax/` |
| [Results](models/index.md#results) and the pages of the variants A to E | `docs/results/*.md` | `uv run python publish_results.py <report>` in `docs/` |
| [Pinned models](sbml2jax/models.md) | `sbml2jax/examples/models/models.toml`, `sbml2jax/examples/verify_model.py` | edited by hand |

The workflow `.github/workflows/docs.yml` regenerates `docs/content/examples/absorption.py` and fails if it differs from the committed file, writes the walk-through pages and those of the chapters, tests the build scripts, builds the site with `--strict` on every pull request, and publishes it to GitHub Pages on every push to `main`. The site is https://matthiaskoenig.github.io/neural-ode/; GitHub Pages is enabled in the settings of the repository (Pages, source "GitHub Actions").
