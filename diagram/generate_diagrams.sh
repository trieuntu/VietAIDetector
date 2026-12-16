#!/bin/bash
# Compile Graphviz architecture diagram to PDF, SVG, EPS, and PNG.
set -eo pipefail
cd "$(dirname "$0")"

echo "Generating Architecture Diagrams..."

if ! command -v dot &> /dev/null; then
    echo "Error: 'dot' command could not be found. Please install graphviz."
    echo "Ubuntu/Debian: sudo apt install graphviz"
    echo "Mac/Homebrew: brew install graphviz"
    exit 1
fi

dot -Tpdf architecture.dot -o architecture.pdf
dot -Teps:cairo architecture.dot | LC_ALL=C sed 's/[[:blank:]]*$//' > architecture.eps
dot -Tsvg architecture.dot -o architecture.svg
dot -Tpng architecture.dot -o architecture.png -Gdpi=300

echo "Done! Generated architecture.pdf, architecture.eps, architecture.svg, architecture.png."
