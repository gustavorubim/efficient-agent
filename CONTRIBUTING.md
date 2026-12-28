# Contributing to Efficient Agent

Thanks for helping improve this project.

1. Open a focused issue or pull request describing the problem and expected result.
2. Work on a separate branch; keep functional and documentation changes easy to review.
3. Run the documented checks before opening the PR.

```bash
python -m py_compile efficient_deep_agent.py efficient_adk_agent.py efficient_adk_kernel_agent.py
```

CI compiles the three standalone Python entry points as a dependency-free syntax check. It does not invoke an LLM or prove behavioral correctness. Manual changes to agent behavior should be evaluated separately on isolated tasks.

Use a small synthetic or public, redistributable example in reports. Do not commit credentials, private source documents, local configuration, generated model weights, or unrelated artifacts. For a proposed new dependency or resource, explain its purpose and license.

Describe the check you ran, include its output or a reproducible command, and disclose untested paths. Tests should not require live credentials or expensive model training in routine CI. Update documentation when a user-facing behavior changes.
