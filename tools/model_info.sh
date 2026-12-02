#!/bin/bash
# Records the exact local models used in the paper (run once on the machine that ran them).
# usage: bash tools/model_info.sh ~/Downloads/*.gguf > models.md
echo "# Models used in the experiments"
echo
echo "Ollama version: $(ollama --version 2>&1 | tail -1)"
echo
for m in $(ollama list | awk 'NR>1{print $1}'); do
  echo "## $m"
  echo '```'
  ollama show "$m"
  echo "--- FROM line and parameters of the Modelfile:"
  ollama show --modelfile "$m" | grep -E '^(FROM|PARAMETER)'
  echo '```'
done
echo
echo "## GGUF files (sha256)"
echo '```'
for f in "$@"; do shasum -a 256 "$f" | sed "s|  .*/|  |"; done
echo '```'
