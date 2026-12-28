# Security policy

Efficient Agent is a research/tooling project maintained on a best-effort basis, with no guaranteed response time or supported release schedule.

Do not post secrets, private documents, exploit details, or sensitive logs in public issues. If the repository's GitHub **Security → Report a vulnerability** option is available, use it for a private report. Otherwise, open a minimal public issue asking the maintainer for a private reporting channel, without including sensitive technical details.

Provide affected revision, impact, and a minimal reproducible case using synthetic material.

These agents can execute commands with the invoking user's privileges. The approval heuristic is not a sandbox; use an isolated workspace or container for untrusted code. Keep provider keys in environment variables and review tool permissions.
