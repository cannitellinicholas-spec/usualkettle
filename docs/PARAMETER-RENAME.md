# Exact Python parameter renames

For a standalone snippet, use the following command to generate the edit locally. It reads the input once, writes only the result to stdout, and never executes the snippet or contacts a model. Use a separate output path.

```sh
python3 tools/kettle_cli.py rename n size input.py > result.py
python3 tools/kettle_cli.py rename n size input.py --check proposed.py
```

The standalone `tools/kettle_rename.py` accepts the same arguments after `rename`. A dash means stdin. Validation exits with 0 for the exact edit, 1 for an unexpected change and 2 for an unsupported input or read error. It accepts one optional final newline. It rejects Markdown and extra commentary.

The command uses Python syntax tree locations to change parameter declarations and references. It preserves string spelling, attribute names, comments, whitespace and longer identifiers. It accepts at most 16 plain functions in a 64 KiB UTF-8 snippet. Each function must declare the parameter. The supported syntax is deliberately small. Nested scopes, annotated or default parameters, comprehensions, keyword calls, unsupported syntax and collisions are rejected. Review external callers separately, especially those passing the old name by keyword.

For model-assisted edits, attach the original source and both parameter names to the watchdog before accepting output.

```python
from tools.semantic_watchdog import ModelResponse, TaskSpec, validate_response

source = "def tag(n): return ('n', n + 1)"
job = TaskSpec("tag-edit", expect_python=True, python_rename=(source, "n", "size"))
reply = ModelResponse(content="def tag(size): return ('size', size + 1)")
assert not validate_response(reply, job).ok
```

Keep the source in the caller's trusted request. The validator never derives the allowed change from the model response. Plain chat requests do not enable this contract automatically.
