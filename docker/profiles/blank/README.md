# PepForge Blank Baseline Profile

Read-only template mounted at `/templates/profile` for zero-shot / unassisted baselines.
`entrypoint.sh` copies this into ephemeral `/tmp/agent_home` and points `HOME`, `CLAUDE_CONFIG_DIR`, and `CODEX_HOME` there.

- No `CLAUDE.md`
- No skills or custom MCP servers
- Auto-memory / persistent user history disabled at SDK & CLI invocation level
