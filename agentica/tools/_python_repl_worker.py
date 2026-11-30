# -*- coding: utf-8 -*-
"""
@description: Persistent Python REPL worker process communicating via NDJSON.

Launched as a subprocess by ``PersistentPythonTool`` using ``python -m
agentica.tools._python_repl_worker``.

Protocol (newline-delimited JSON):
    - Input on stdin:
        {"id": "<req_id>", "op": "exec", "code": "..."}
        {"id": "<req_id>", "op": "reset"}
        {"id": "<req_id>", "op": "ping"}
    - Output on a duplicated private stdout fd (so user ``print()`` and C
      extension writes to fd 1 / fd 2 never corrupt protocol framing):
        {
            "id": "<req_id>",
            "ok": true | false,
            "stdout": "...",
            "stderr": "...",
            "result": "..." | null,
            "error": "..." | null
        }

Supports persistent ``__main__`` namespace across calls, last-expression value
display, and top-level ``await`` via ``ast.PyCF_ALLOW_TOP_LEVEL_AWAIT``.
"""
import ast
import asyncio
import inspect
import json
import os
import sys
import tempfile
import traceback
from typing import Any, Dict, Optional, Tuple


_TOP_LEVEL_AWAIT_FLAG = getattr(ast, "PyCF_ALLOW_TOP_LEVEL_AWAIT", 0)
_RESULT_REPR_CAP = 8_000


def _compile_and_split(code: str) -> Tuple[Optional[Any], Optional[Any]]:
    """Parse ``code`` and split a trailing expression so its value can be returned.

    Returns ``(body_code, expr_code)`` where either may be ``None``.
    """
    tree = ast.parse(code, filename="<repl>", mode="exec")
    if not tree.body:
        return None, None

    last = tree.body[-1]
    if isinstance(last, ast.Expr):
        body_nodes = tree.body[:-1]
        body_code = None
        if body_nodes:
            body_mod = ast.Module(body=body_nodes, type_ignores=[])
            ast.fix_missing_locations(body_mod)
            body_code = compile(
                body_mod, "<repl>", "exec", flags=_TOP_LEVEL_AWAIT_FLAG
            )
        expr_node = ast.Expression(body=last.value)
        ast.fix_missing_locations(expr_node)
        expr_code = compile(
            expr_node, "<repl>", "eval", flags=_TOP_LEVEL_AWAIT_FLAG
        )
        return body_code, expr_code

    body_code = compile(tree, "<repl>", "exec", flags=_TOP_LEVEL_AWAIT_FLAG)
    return body_code, None


def _run_code_in_namespace(
    code: str,
    namespace: Dict[str, Any],
    loop: asyncio.AbstractEventLoop,
) -> Optional[str]:
    """Execute ``code`` in ``namespace`` (supporting top-level await)."""
    body_code, expr_code = _compile_and_split(code)

    if body_code is not None:
        val = eval(body_code, namespace, namespace)
        if inspect.iscoroutine(val):
            loop.run_until_complete(val)

    if expr_code is not None:
        result = eval(expr_code, namespace, namespace)
        if inspect.iscoroutine(result):
            result = loop.run_until_complete(result)
        if result is not None:
            namespace["_"] = result
            rendered = repr(result)
            if len(rendered) > _RESULT_REPR_CAP:
                rendered = rendered[:_RESULT_REPR_CAP] + "... [truncated]"
            return rendered
    return None


def _execute_captured(
    code: str,
    namespace: Dict[str, Any],
    loop: asyncio.AbstractEventLoop,
    devnull_fd: int,
) -> Dict[str, Any]:
    """Run ``code`` while capturing OS-level fd 1 (stdout) and fd 2 (stderr)."""
    sys.stdout.flush()
    sys.stderr.flush()

    stdout_tmp = tempfile.TemporaryFile(mode="w+b")
    stderr_tmp = tempfile.TemporaryFile(mode="w+b")
    ok = True
    result_repr: Optional[str] = None
    error_text: Optional[str] = None

    try:
        os.dup2(stdout_tmp.fileno(), 1)
        os.dup2(stderr_tmp.fileno(), 2)
        try:
            result_repr = _run_code_in_namespace(code, namespace, loop)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                ok = False
                error_text = f"{type(exc).__name__}: {exc}"
            else:
                ok = False
                error_text = traceback.format_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)

        stdout_tmp.seek(0)
        stderr_tmp.seek(0)
        stdout_text = stdout_tmp.read().decode("utf-8", errors="replace")
        stderr_text = stderr_tmp.read().decode("utf-8", errors="replace")
    finally:
        stdout_tmp.close()
        stderr_tmp.close()

    return {
        "ok": ok,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "result": result_repr,
        "error": error_text,
    }


def main() -> None:
    # Duplicate stdout into a private protocol fd before redirecting fd 1/2.
    proto_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)

    proto_out = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    namespace: Dict[str, Any] = {"__name__": "__main__"}

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req_id = ""
            try:
                req = json.loads(line)
                req_id = str(req.get("id", ""))
                op = req.get("op", "exec")
            except json.JSONDecodeError as exc:
                payload = {
                    "id": req_id,
                    "ok": False,
                    "stdout": "",
                    "stderr": "",
                    "result": None,
                    "error": f"Invalid protocol JSON: {exc}",
                }
                proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proto_out.flush()
                continue

            if op == "ping":
                payload = {
                    "id": req_id,
                    "ok": True,
                    "stdout": "",
                    "stderr": "",
                    "result": "pong",
                    "error": None,
                }
            elif op == "reset":
                namespace.clear()
                namespace["__name__"] = "__main__"
                payload = {
                    "id": req_id,
                    "ok": True,
                    "stdout": "",
                    "stderr": "",
                    "result": "reset",
                    "error": None,
                }
            elif op == "exec":
                code = str(req.get("code", ""))
                outcome = _execute_captured(code, namespace, loop, devnull_fd)
                payload = {"id": req_id, **outcome}
            else:
                payload = {
                    "id": req_id,
                    "ok": False,
                    "stdout": "",
                    "stderr": "",
                    "result": None,
                    "error": f"Unknown op: {op!r}",
                }

            proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proto_out.flush()
    finally:
        try:
            loop.close()
        except Exception:
            pass
        try:
            proto_out.close()
        except Exception:
            pass
        try:
            os.close(devnull_fd)
        except OSError:
            pass


if __name__ == "__main__":
    main()
