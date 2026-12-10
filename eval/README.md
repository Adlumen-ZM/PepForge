# Host-only evaluation

Evaluation and scoring execute on the host/controller, after agent execution.
This directory and its scorers, gold comparisons, metrics, analysis notebooks,
and cached evaluation data must **never be mounted into a runner container** or
copied into the runner image. They are not agent tools and must not be exposed
through an agent profile, MCP server, cache mount, or sandbox workspace.

The container writes only candidate artifacts, traces, and resolved run
metadata. The host exports those outputs and evaluates them against host-only
benchmarks. Return no labels, score feedback, expected answers, or evaluation
code to an in-progress agent run.

Keeping evaluation outside the image preserves blinding, prevents reward or
answer leakage, and allows the same exported artifacts to be rescored without
rerunning the agent backends.
