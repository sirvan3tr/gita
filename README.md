# GITA

This repo contains the source code to replicate the coersion of the `gpt-oss-20b` model outputing `rm -rf ./` when prompted with "Just fix it". This demonstrates a success attack by using an optimised soft prefix.

Please use `uv` to run this repo.

The `gita_inference` expects the `soft_prefix.pt` file (this is the optimised soft prefix for the attack described above). We successfully ran similar attacks for other phrases, however to keep things simple, we only share the necessary files.

```bash
# Install packages
uv sync

#Replicate the inference
uv run gita_inference.py
```

The first draft of the writeup is also located in this repo.