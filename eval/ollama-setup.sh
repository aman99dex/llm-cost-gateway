#!/bin/sh
# Local models for development and the evals. num_thread matters: by default Ollama uses every
# core, and on a laptop CPU with fast and slow cores that was over 100 times slower.
set -e
docker run -d --name ollama-lab -p 127.0.0.1:11434:11434 -v ollama-lab:/root/.ollama ollama/ollama:latest 2>/dev/null || docker start ollama-lab
sleep 3
for pair in small=qwen2.5:1.5b embed=all-minilm; do
  docker exec ollama-lab sh -c "ollama pull ${pair#*=} && printf 'FROM ${pair#*=}\nPARAMETER num_thread 4\n' > /tmp/m && ollama create ${pair%%=*} -f /tmp/m"
done
