#!/usr/bin/env python3
"""Exact parameter edits in simple standalone Python functions, without inference."""
import argparse
import ast
import keyword
import sys

LIMIT = 65536


class UnsupportedRename(ValueError):
    """The input is outside the simple, source-preserving rename contract."""


def require(condition, message):
    if not condition:
        raise UnsupportedRename(message)


def rename_parameter(source: str, old: str, new: str) -> str:
    """Replace only parameter and Name spans. Reject ambiguous or unsupported input."""
    require(isinstance(source, str) and 0 < len(source) <= LIMIT, "invalid source size")
    for name in (old, new):
        require(isinstance(name, str) and name.isascii() and name.isidentifier()
                and not keyword.iskeyword(name) and name != "__debug__", "invalid identifier")
    require(old != new, "names are identical")
    try:
        raw = source.encode("utf-8")
        require(len(raw) <= LIMIT and b"\r" not in raw.replace(b"\r\n", b""), "unsupported text")
        tree = ast.parse(source)
        compile(tree, "<input>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise UnsupportedRename("invalid Python input") from exc

    # Python AST columns count UTF-8 bytes, including when preceding text is non-ASCII.
    offsets = [0] + [i + 1 for i, byte in enumerate(raw) if byte == 10]
    allowed = (ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If,
               ast.Compare, ast.Is, ast.IsNot, ast.Constant, ast.Subscript,
               ast.Dict, ast.List, ast.Tuple, ast.Attribute, ast.Assign, ast.BinOp,
               ast.Add, ast.Or, ast.BoolOp, ast.Slice, ast.Call, ast.Name,
               ast.Load, ast.Store)
    if sys.version_info < (3, 9):
        allowed += (ast.Index,)
    spans = []
    require(1 <= len(tree.body) <= 16, "expected standalone functions")
    for fn in tree.body:
        require(isinstance(fn, ast.FunctionDef) and not fn.decorator_list
                and fn.returns is None and not getattr(fn, "type_params", ()),
                "expected plain function definitions")
        args = fn.args
        require(not (args.posonlyargs or args.kwonlyargs or args.defaults or
                     args.vararg or args.kwarg or any(a.annotation for a in args.args)),
                "unsupported parameter list")
        names = [a.arg for a in args.args]
        require(old in names and new not in names, "parameter missing or target name occupied")
        for node in ast.walk(fn):
            require(isinstance(node, allowed), "unsupported syntax or scope")
            if isinstance(node, ast.FunctionDef):
                require(node is fn, "nested scope")
            if isinstance(node, ast.Call):
                safe_builtin = isinstance(node.func, ast.Name) and node.func.id == "bool"
                require((safe_builtin or isinstance(node.func, ast.Attribute)) and not node.keywords,
                        "unsupported call")
            if isinstance(node, ast.Name):
                require(node.id != new, "edit would capture an existing name")
            if ((isinstance(node, ast.arg) and node.arg == old) or
                    (isinstance(node, ast.Name) and node.id == old)):
                start = offsets[node.lineno - 1] + node.col_offset
                end = offsets[node.end_lineno - 1] + node.end_col_offset
                require(raw[start:end] == old.encode("ascii"), "ambiguous identifier spelling")
                spans.append((start, end))

    require(len(raw) + len(spans) * (len(new) - len(old)) <= LIMIT, "result too large")
    parts = []
    pos = 0
    for start, end in sorted(spans):
        require(start >= pos, "overlapping source spans")
        parts.extend((raw[pos:start], new.encode("ascii")))
        pos = end
    parts.append(raw[pos:])
    result = b"".join(parts)
    require(len(result) <= LIMIT, "result too large")
    return result.decode("utf-8")


def matches(expected: str, candidate: str) -> bool:
    """Allow only the presence or absence of one final line ending."""
    if not isinstance(candidate, str):
        return False
    newline = "\r\n" if "\r\n" in expected else "\n"
    alternate = expected[:-len(newline)] if expected.endswith(newline) else expected + newline
    return candidate == expected or candidate == alternate


def add_arguments(parser):
    parser.add_argument("old", help="current parameter name")
    parser.add_argument("new", help="replacement name")
    parser.add_argument("source", nargs="?", default="-", help="UTF-8 file or - for stdin")
    parser.add_argument("--check", metavar="REPLY", help="validate a reply file instead of printing code")


def _read(path):
    if path == "-":
        data = sys.stdin.buffer.read(LIMIT + 1)
    else:
        with open(path, "rb") as stream:
            data = stream.read(LIMIT + 1)
    require(len(data) <= LIMIT, "input too large")
    return data.decode("utf-8")


def run(args):
    try:
        require(not (args.source == args.check == "-"), "only one input may use stdin")
        result = rename_parameter(_read(args.source), args.old, args.new)
        if args.check is not None:
            if not matches(result, _read(args.check)):
                print("Rejected edits outside the requested rename.", file=sys.stderr)
                return 1
        else:
            sys.stdout.buffer.write(result.encode("utf-8"))
        return 0
    except (OSError, UnicodeError, UnsupportedRename) as exc:
        print("Cannot perform exact rename:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    sys.exit(run(parser.parse_args()))
