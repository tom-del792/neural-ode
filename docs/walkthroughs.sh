#!/usr/bin/env sh
# Writes the walk-through notebooks of the modules as pages of the documentation:
# their text and code, without executing them. The pages are generated, not
# committed (see .gitignore). Run from anywhere:
#
#   sh docs/walkthroughs.sh
set -eu
docs=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# page MODULE NOTEBOOK PAGE: MODULE/notebooks/NOTEBOOK.ipynb as content/PAGE.md
page() {
    module=$1 notebook=$2 page=$3
    # figures of an earlier version of the page
    rm -rf "$docs/content/${page}_files"
    # the note goes below the title, the first line of every notebook
    note="This page shows the text and the code of the notebook, without tables and figures. To see them, open \`$module/notebooks/$notebook.ipynb\` in the environment of \`$module/\` (\`uv sync --extra dev\`) and run it."
    uv run --directory "$docs" --locked jupyter nbconvert --to markdown \
        "../$module/notebooks/$notebook.ipynb" --output-dir "$work" --output "$notebook"
    awk -v note="$note" '{ print } !done && /^# / { print "\n!!! note\n\n    " note; done = 1 }' \
        "$work/$notebook.md" > "$docs/content/$page.md"
}

page sbml2jax walkthrough sbml2jax/walkthrough
page hybridode walkthrough_a_mechanistic models/walkthrough-a-mechanistic
page hybridode walkthrough_b_simple_nn models/walkthrough-b-simple-nn
page hybridode walkthrough_c_spline models/walkthrough-c-spline
page hybridode walkthrough_d_neural_ode models/walkthrough-d-neural-ode
page hybridode walkthrough_e_latent_ode models/walkthrough-e-latent-ode
page hybridode walkthrough_model_comparison models/walkthrough-model-comparison
# notebooks/walkthrough_a_studydataexploration.ipynb is not a page: it needs a local copy of the study data
