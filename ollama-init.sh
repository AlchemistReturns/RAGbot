#!/bin/sh
set -e

# Start Ollama server in background
ollama serve &

# Give it a moment to start
sleep 3

# Pull lightweight test models
ollama pull tinyllama
ollama pull nomic-embed-text

# Keep container alive
wait
