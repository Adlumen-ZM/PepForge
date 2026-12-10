# Host-only benchmark assets

This directory belongs to the **controller side** of PepForge. Benchmark
papers, gold answers, expected records, labels, and experiment manifests are
evaluation inputs and must never be mounted into an agent runner container.

In particular, do not add this directory to Docker bind mounts, image build
context copies, agent profiles, workspace caches, or `PYTHONPATH`. The runner
receives only explicitly authorized paper materials and the read-only
`contract.json` and `parsed.md` files staged in its `/tmp/work` sandbox.
Reference answers and scoring metadata remain on the host.

Export only agent-produced artifacts for scoring after the container exits.
When a benchmark contract is required, pass an approved copy through an
explicit controller-to-sandbox staging step rather than exposing this tree.
This separation prevents answer leakage and preserves controlled comparisons
between presets.
