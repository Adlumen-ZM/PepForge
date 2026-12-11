# PepForge

Multi-agent peptide literature-to-database curation framework with reproducible Docker isolation.

## Quick Start: Build `pepforge-runner:v0.1.0`

```bash
docker build -f docker/Dockerfile -t pepforge-runner:v0.1.0 -t pepforge-runner:v0.1 .
```

## Run Isolation Smoke Check

```bash
docker run --rm --memory=2g --cpus=2 \
  -v "$(pwd)/docker/profiles/blank:/templates/profile:ro" \
  pepforge-runner:v0.1.0 \
  python -c "import claude_agent_sdk, fastmcp, fitz, pdfplumber, Bio; print('OK')"
```

## License

PepForge is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
