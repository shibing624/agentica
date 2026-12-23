# -*- coding: utf-8 -*-
"""Tests for BuiltinFileTool (read / write / glob / grep)."""
import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

import pytest

from agentica.tools.builtin import BuiltinFileTool


class _BlockingStream:
    def __init__(self, started: asyncio.Event):
        self._started = started

    async def readuntil(self, sep=b"\n"):
        self._started.set()
        await asyncio.Future()

    async def read(self):
        self._started.set()
        await asyncio.Future()


class BlockingSubprocess:
    """Minimal subprocess double whose stdout read blocks until cancelled."""

    def __init__(self):
        self.started = asyncio.Event()
        self.returncode = None
        self._transport = None
        self.stdout = _BlockingStream(self.started)
        self.stderr = _BlockingStream(self.started)

    async def communicate(self):
        self.started.set()
        await asyncio.Future()



class TestBuiltinFileToolReadFile:
    async def test_parallel_reads_do_not_dispatch_every_line_to_the_host_executor(self, file_tool, tmp_dir, monkeypatch):
        path = Path(tmp_dir, "rows.txt")
        path.write_text("row\n" * 300)
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor
        pools = []

        def record(executor, fn, *args):
            pools.append(executor)
            return submit(executor, fn, *args)

        monkeypatch.setattr(loop, "run_in_executor", record)
        head, tail = await asyncio.gather(file_tool.read_file(str(path), limit=1), file_tool.read_file(str(path), tail=1))
        assert "1-1 of 300" in head and "300-300 of 300" in tail
        assert len(pools) == 2 and None not in pools

    def test_empty_file_returns_empty_notice(self, file_tool, tmp_dir):
        fp = os.path.join(tmp_dir, "empty.txt")
        Path(fp).touch()
        result = asyncio.run(file_tool.read_file(fp))
        assert "File is empty:" in result
        assert "<system-reminder>" not in result

    def test_read_simple_file(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "test.txt")
        p.write_text("line1\nline2\nline3\n")
        result = asyncio.run(file_tool.read_file(str(p)))
        assert "line1" in result
        assert "line2" in result
        assert "line3" in result
        assert "[File metadata:" not in result

    def test_read_file_with_offset_limit(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "lines.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 21)))
        # Read lines 5-9 (offset=4, limit=5)
        result = asyncio.run(file_tool.read_file(str(p), offset=4, limit=5))
        assert "line5" in result
        assert "line9" in result
        # line1 should not be present since offset skips it
        assert "line1\t" not in result  # Use tab to avoid matching "line10"

    def test_read_nonexistent_file_returns_path_state(self, file_tool, tmp_dir):
        existing = Path(tmp_dir, "src")
        existing.mkdir()
        candidate = existing / "usage.py"
        candidate.write_text("x = 1\n")

        with pytest.raises(FileNotFoundError) as exc:
            asyncio.run(file_tool.read_file(str(existing / "usage_tracking.py")))

        msg = str(exc.value)
        assert msg == f"File not found: {existing / 'usage_tracking.py'}"
        assert "Resolved path:" not in msg
        assert "Nearest existing parent:" not in msg
        assert "Candidate paths:" not in msg
        assert str(candidate) not in msg
        assert "Next step:" not in msg

    def test_read_long_lines_truncated(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "long.txt")
        p.write_text("A" * 5000 + "\n")
        result = asyncio.run(file_tool.read_file(str(p)))
        # Default max_line_length is 2000, line should be truncated with "..."
        assert "..." in result

    def test_read_file_shows_line_numbers(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "numbered.txt")
        p.write_text("alpha\nbeta\ngamma\n")
        result = asyncio.run(file_tool.read_file(str(p)))
        # Should contain line numbers (cat -n format)
        assert "\t" in result  # tab separator between line number and content


class TestReadFileRejectsBinary:
    """A binary file must fail loudly, not decode into mojibake.

    ``open(..., errors='ignore')`` turned a PNG into ~500 numbered lines of
    ``IHDR``/``iCCP`` garbage: measured 1593 wasted tokens on one screenshot,
    and the model then reasons over chunk names as if they were content. The
    error names the real format so the caller knows the file was fine and the
    *tool* was wrong for it.
    """

    def test_png_is_refused_and_names_the_format(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "clip.png")
        p.write_bytes(
            b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 400
        )

        with pytest.raises(ValueError) as exc:
            asyncio.run(file_tool.read_file(str(p)))

        msg = str(exc.value)
        assert "PNG" in msg
        # The bytes themselves must not reach the caller.
        assert "IHDR" not in msg

    def test_refusal_points_a_vision_model_at_the_image(self, file_tool, tmp_dir):
        """The image is readable — by the model's eyes, not by this tool."""
        p = Path(tmp_dir, "shot.jpg")
        p.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 200)

        with pytest.raises(ValueError) as exc:
            asyncio.run(file_tool.read_file(str(p)))

        assert "image" in str(exc.value).lower()

    def test_non_image_binary_is_refused_too(self, file_tool, tmp_dir):
        """NUL bytes mean binary whatever the extension claims."""
        p = Path(tmp_dir, "data.txt")
        p.write_bytes(b"idx\x00\x01\x02\x00\xff\xfe payload \x00\x00")

        with pytest.raises(ValueError) as exc:
            asyncio.run(file_tool.read_file(str(p)))

        assert "binary" in str(exc.value).lower()

    def test_extension_alone_does_not_refuse_a_text_file(self, file_tool, tmp_dir):
        """Detection is by content: a mislabelled *text* file still reads.

        Guarding on the suffix would refuse this and would also miss the
        ``data.txt`` case above.
        """
        p = Path(tmp_dir, "notreally.png")
        p.write_text("this is plain text\nsecond line\n")

        result = asyncio.run(file_tool.read_file(str(p)))

        assert "this is plain text" in result

    def test_utf8_and_bom_text_still_read(self, file_tool, tmp_dir):
        """Multi-byte UTF-8 and a BOM are text, not binary."""
        p = Path(tmp_dir, "cn.md")
        p.write_bytes("\ufeff# 标题\n中文正文\n".encode("utf-8"))

        result = asyncio.run(file_tool.read_file(str(p)))

        assert "中文正文" in result

    def test_tail_read_of_binary_is_refused_as_well(self, file_tool, tmp_dir):
        """The tail path skips the size guard; it must not skip this one."""
        p = Path(tmp_dir, "clip2.png")
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 300)

        with pytest.raises(ValueError):
            asyncio.run(file_tool.read_file(str(p), tail=50))


class TestMissingPathErrors:
    """Missing-path errors expose path state without guessing candidates."""

    def test_grep_missing_path_does_not_suggest_candidates(self, file_tool, tmp_dir):
        existing = Path(tmp_dir, "src")
        existing.mkdir()
        (existing / "config.py").write_text("X = 1\n")

        with pytest.raises(FileNotFoundError) as exc:
            asyncio.run(file_tool.grep("class .*Config", path="missing-dir/config.py"))

        msg = str(exc.value)
        assert msg == "Path not found: missing-dir/config.py"
        assert "Resolved path:" not in msg
        assert "Nearest existing parent:" not in msg
        assert "Did you mean:" not in msg
        assert "src/config.py" not in msg
        assert "Next step:" not in msg

    def test_glob_missing_path_does_not_suggest_candidates(self, file_tool, tmp_dir):
        Path(tmp_dir, "src").mkdir()
        Path(tmp_dir, "src", "config.py").write_text("X = 1\n")

        with pytest.raises(FileNotFoundError) as exc:
            asyncio.run(file_tool.glob("*.py", path="missing-dir/config.py"))

        msg = str(exc.value)
        assert "Directory not found:" in msg
        assert "Did you mean:" not in msg
        assert "run glob '**/config.py'" not in msg

    def test_apply_patch_missing_path_does_not_suggest_candidates(self, file_tool, tmp_dir):
        Path(tmp_dir, "src").mkdir()
        Path(tmp_dir, "src", "config.py").write_text("X = 1\n")

        with pytest.raises(FileNotFoundError) as exc:
            asyncio.run(file_tool.apply_patch(
                "*** Begin Patch\n"
                "*** Update File: missing-dir/config.py\n"
                "@@\n"
                "-a\n"
                "+b\n"
                "*** End Patch"
            ))

        msg = str(exc.value)
        assert "File not found:" in msg or "not found" in msg.lower()
        assert "Did you mean:" not in msg
        assert "src/config.py" not in msg


class TestBuiltinFileToolReadCorrectness:
    """read_file always reflects current disk content (no memoization)."""

    def test_second_read_returns_same_content(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "cached.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 11)))
        r1 = asyncio.run(file_tool.read_file(str(p)))
        r2 = asyncio.run(file_tool.read_file(str(p)))
        assert r1 == r2  # no cache: each call re-reads, content identical

    def test_external_size_change_reflected(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "ext_size.txt")
        p.write_text("v1")
        asyncio.run(file_tool.read_file(str(p)))
        p.write_text("v2 with more bytes")
        r2 = asyncio.run(file_tool.read_file(str(p)))
        assert "v2 with more bytes" in r2

    def test_external_mtime_only_change_reflected(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "ext_mtime.txt")
        p.write_text("same-size-a")
        asyncio.run(file_tool.read_file(str(p)))
        p.write_text("same-size-b")  # identical size, different content
        st = p.stat()
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        r2 = asyncio.run(file_tool.read_file(str(p)))
        assert "same-size-b" in r2

    def test_apply_patch_reflected_on_next_read(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "edit.txt")
        p.write_text("hello world\n")
        asyncio.run(file_tool.read_file(str(p)))
        asyncio.run(file_tool.apply_patch(
            "*** Begin Patch\n"
            "*** Update File: edit.txt\n"
            "@@\n"
            "-hello world\n"
            "+hello agentica\n"
            "*** End Patch"
        ))
        r = asyncio.run(file_tool.read_file(str(p)))
        assert "hello agentica" in r
        assert "hello world" not in r

    def test_write_file_reflected_on_next_read(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "w.txt")
        p.write_text("old content")
        asyncio.run(file_tool.read_file(str(p)))
        asyncio.run(file_tool.write_file(str(p), "new content"))
        r = asyncio.run(file_tool.read_file(str(p)))
        assert "new content" in r
        assert "old content" not in r

    def test_offset_and_limit_select_distinct_windows(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "pages.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 21)))
        r1 = asyncio.run(file_tool.read_file(str(p), offset=0, limit=5))
        r2 = asyncio.run(file_tool.read_file(str(p), offset=5, limit=5))
        assert r1 != r2
        assert "line6" in r2 and "line6" not in r1

    def test_read_file_tail_last_lines(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "tail.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 11)))
        result = asyncio.run(file_tool.read_file(str(p), tail=3))
        assert "line8" in result and "line10" in result
        assert "line7" not in result
        assert "line1\t" not in result

    def test_read_file_negative_offset_is_tail_window(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "neg.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 11)))
        result = asyncio.run(file_tool.read_file(str(p), offset=-4, limit=4))
        assert "line7" in result and "line10" in result
        assert "line6" not in result

    def test_read_file_negative_offset_limit_takes_oldest_of_window(self, file_tool, tmp_dir):
        """offset=-4 opens a 4-line window on the end; limit=2 keeps its
        oldest lines (7,8 of 10), matching positive-offset semantics."""
        p = Path(tmp_dir, "win.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 11)))
        result = asyncio.run(file_tool.read_file(str(p), offset=-4, limit=2))
        assert "line7" in result and "line8" in result
        assert "line9" not in result and "line10" not in result

    def test_effective_tail_treats_zero_as_omit(self):
        from agentica.tools.builtin.file_tool import _effective_tail

        assert _effective_tail(None) is None
        assert _effective_tail(0) is None
        assert _effective_tail("0") is None
        assert _effective_tail(3) == 3
        assert _effective_tail(-3) == 3

    def test_read_file_tail_zero_reads_from_start(self, file_tool, tmp_dir):
        """tail=0 is omit, not an error — models send it for a top-of-file page."""
        p = Path(tmp_dir, "zero.txt")
        p.write_text("a\nb\nc\n")
        result = asyncio.run(file_tool.read_file(str(p), tail=0))
        assert "a" in result and "b" in result

    def test_read_file_negative_tail_is_last_n_lines(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "neg_tail.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 11)))
        result = asyncio.run(file_tool.read_file(str(p), tail=-3))
        assert "line8" in result and "line10" in result
        assert "line7" not in result

    def test_read_file_tail_larger_than_file_returns_all(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "short.txt")
        p.write_text("\n".join(f"line{i}" for i in range(1, 4)))
        result = asyncio.run(file_tool.read_file(str(p), tail=700))
        assert "line1" in result and "line3" in result

    def test_read_file_tail_beats_large_file_guard(self, file_tool, tmp_dir):
        """tail holds a bounded number of lines on any file size — the 256KB
        guard must not reject the call its own error message recommends."""
        p = Path(tmp_dir, "big.log")
        n = 500
        p.write_text("\n".join(f"row{i} {'x' * 800}" for i in range(1, n + 1)))
        assert p.stat().st_size > file_tool.MAX_FILE_SIZE_BYTES

        result = asyncio.run(file_tool.read_file(str(p), tail=5))
        assert f"row{n}" in result and f"row{n - 4}" in result
        assert f"row{n - 5}" not in result

        result = asyncio.run(file_tool.read_file(str(p), offset=-3))
        assert f"row{n}" in result and f"row{n - 2}" in result

    def test_read_file_bounded_read_of_large_file_is_allowed(self, file_tool, tmp_dir):
        """The guard measures what is returned, not the file: `limit=1` on a
        multi-MB JSONL must return its first record (production refused it)."""
        p = Path(tmp_dir, "big.jsonl")
        p.write_text("\n".join(f'{{"id": {i}, "pad": "{"y" * 8000}"}}' for i in range(400)))
        assert p.stat().st_size > file_tool.MAX_FILE_SIZE_BYTES

        result = asyncio.run(file_tool.read_file(str(p), limit=1))
        assert '{"id": 0,' in result
        assert '"id": 1,' not in result
        assert "[Showing lines 1-1 of 400 total lines]" in result

    def test_read_file_window_over_the_cap_is_refused(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "wide.txt")
        p.write_text("\n".join("z" * 1900 for _ in range(600)))

        with pytest.raises(ValueError, match="Pass a smaller limit") as exc:
            asyncio.run(file_tool.read_file(str(p)))
        message = str(exc.value)
        assert "Lines 1-500" in message and "600 lines" in message
        assert "zzzz" not in message

        result = asyncio.run(file_tool.read_file(str(p), limit=50))
        assert "[Showing lines 1-50 of 600 total lines]" in result

    def test_read_file_tail_times_out_on_slow_scan(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "slow.log")
        p.write_text("x\n")

        async def hang(*args, **kwargs):
            await asyncio.sleep(1)
            return "", 0, 1, 0

        with patch.object(file_tool, "_read_window", hang), \
             patch("agentica.tools.builtin.file_tool._READ_TIMEOUT", 0.05):
            with pytest.raises(TimeoutError, match="from the end"):
                asyncio.run(file_tool.read_file(str(p), tail=1))

    def test_read_file_forward_times_out_on_slow_scan(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "slow_fwd.log")
        p.write_text("x\n")

        async def hang(*args, **kwargs):
            await asyncio.sleep(1)
            return "", 0, 1, 0

        with patch.object(file_tool, "_read_window", hang), \
             patch("agentica.tools.builtin.file_tool._READ_TIMEOUT", 0.05):
            with pytest.raises(TimeoutError, match="timed out"):
                asyncio.run(file_tool.read_file(str(p), offset=0, limit=10))

    def test_read_file_tail_window_over_cap_is_refused(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "wide_tail.txt")
        p.write_text("\n".join("z" * 1900 for _ in range(600)))

        with pytest.raises(ValueError, match="Pass a smaller tail or limit") as exc:
            asyncio.run(file_tool.read_file(str(p), tail=500))
        message = str(exc.value)
        assert "Lines 101-600" in message and "600 lines" in message

    def test_read_file_offset_past_eof_reports_total_lines(self, file_tool, tmp_dir):
        p = Path(tmp_dir, "short_eof.txt")
        p.write_text("a\nb\nc\n")

        result = asyncio.run(file_tool.read_file(str(p), offset=10, limit=5))
        assert "Offset 10 is beyond end of file" in result
        assert "(3 total lines)" in result
        assert "[Showing lines" not in result


class TestBuiltinFileToolWriteFile:
    def test_write_result_carries_actual_file_change(self, file_tool, tmp_dir):
        fp = os.path.join(tmp_dir, "existing.txt")
        Path(fp).write_text("before\n")

        result = asyncio.run(file_tool.write_file(fp, "after\n"))

        assert result.display_meta == {
            "files": [{
                "path": str(Path(fp).resolve()),
                "action": "update",
                "before": "before\n",
                "after": "after\n",
            }]
        }

    def test_write_new_file(self, file_tool, tmp_dir):
        fp = os.path.join(tmp_dir, "new.txt")
        result = asyncio.run(file_tool.write_file(fp, "hello world"))
        assert "Created" in result
        assert Path(fp).read_text() == "hello world"

    def test_write_overwrite_file(self, file_tool, tmp_dir):
        fp = os.path.join(tmp_dir, "existing.txt")
        Path(fp).write_text("old")
        result = asyncio.run(file_tool.write_file(fp, "new content"))
        assert "Updated" in result
        assert Path(fp).read_text() == "new content"

    def test_write_creates_parent_dirs(self, file_tool, tmp_dir):
        fp = os.path.join(tmp_dir, "a", "b", "c.txt")
        result = asyncio.run(file_tool.write_file(fp, "nested"))
        assert "Created" in result
        assert Path(fp).read_text() == "nested"

    def test_write_returns_absolute_path(self, file_tool, tmp_dir):
        fp = os.path.join(tmp_dir, "abs.txt")
        result = asyncio.run(file_tool.write_file(fp, "test"))
        # Result should contain the absolute path
        assert tmp_dir in result


class TestBuiltinFileToolGlob:
    def test_glob_py_files(self, file_tool, tmp_dir):
        Path(tmp_dir, "a.py").write_text("")
        Path(tmp_dir, "b.py").write_text("")
        Path(tmp_dir, "c.txt").write_text("")
        result = asyncio.run(file_tool.glob("*.py", tmp_dir))
        files = json.loads(result)
        assert len(files) == 2
        assert all(f.endswith(".py") for f in files)

    def test_glob_manages_own_timeout(self, file_tool):
        from agentica.tools.builtin.file_tool import _GLOB_TIMEOUT
        fn = file_tool.functions["glob"]
        assert fn.manages_own_timeout is True
        assert _GLOB_TIMEOUT == 20

    def test_glob_default_timeout_still_bounds(self, tmp_dir):
        """When the walk hangs, the hardcoded default still bounds it."""
        import time as _time
        tool = BuiltinFileTool(work_dir=tmp_dir)

        def slow_glob(self, pattern):
            _time.sleep(0.2)
            return iter(())

        with patch("agentica.tools.builtin.file_tool._GLOB_TIMEOUT", 0.05), \
             patch.object(Path, "glob", slow_glob):
            with pytest.raises(TimeoutError, match=r"Narrow `path`"):
                asyncio.run(tool.glob("**/*", str(tmp_dir)))

    def test_glob_timeout_reports_matches_found_before_it(self, tmp_dir):
        """A slow mount that times out mid-walk still names what it reached,
        and the walk thread stops instead of running on behind the next call."""
        import time as _time
        tool = BuiltinFileTool(work_dir=tmp_dir)
        yielded_after_stop = []

        def slow_glob(self, pattern):
            yield self / "found_early.py"
            _time.sleep(0.2)
            yield self / "found_late.py"
            yielded_after_stop.append(True)
            yield self / "never.py"

        with patch("agentica.tools.builtin.file_tool._GLOB_TIMEOUT", 0.05), \
             patch.object(Path, "glob", slow_glob):
            with pytest.raises(TimeoutError) as exc:
                asyncio.run(tool.glob("**/*.py", str(tmp_dir)))
            _time.sleep(0.1)
        message = str(exc.value)
        assert "1 matches before it stopped" in message
        assert "found_early.py" in message
        assert "found_late.py" not in message
        assert yielded_after_stop == []

    def test_glob_recursive(self, file_tool, tmp_dir):
        sub = Path(tmp_dir, "sub")
        sub.mkdir()
        Path(sub, "deep.py").write_text("")
        Path(tmp_dir, "top.py").write_text("")
        result = asyncio.run(file_tool.glob("**/*.py", tmp_dir))
        files = json.loads(result)
        assert len(files) == 2

    def test_glob_no_matches(self, file_tool, tmp_dir):
        result = asyncio.run(file_tool.glob("*.xyz", tmp_dir))
        files = json.loads(result)
        assert files == []

    def test_glob_nonexistent_dir(self, file_tool):
        with pytest.raises(FileNotFoundError):
            asyncio.run(file_tool.glob("*", "/nonexistent_dir_xyz"))

    def test_glob_reports_unreadable_subdirs(self, file_tool, tmp_dir):
        if os.geteuid() == 0:
            pytest.skip("root bypasses chmod 000 permissions")
        Path(tmp_dir, "ok.py").write_text("")
        locked = Path(tmp_dir, "locked")
        locked.mkdir()
        Path(locked, "hidden.py").write_text("")
        os.chmod(locked, 0o000)
        try:
            result = asyncio.run(file_tool.glob("**/*.py", tmp_dir))
        finally:
            os.chmod(locked, 0o755)
        assert "ok.py" in result
        assert "[search incomplete:" in result


class TestBuiltinFileToolGrep:
    def test_grep_schema_omits_timeout_and_multiline(self):
        import inspect
        from agentica.tools.builtin.execute_tool import BuiltinExecuteTool

        grep_params = inspect.signature(BuiltinFileTool.grep).parameters
        glob_params = inspect.signature(BuiltinFileTool.glob).parameters
        wait_params = inspect.signature(BuiltinExecuteTool.wait).parameters
        execute_params = inspect.signature(BuiltinExecuteTool.execute).parameters
        assert "timeout" not in grep_params
        assert "multiline" not in grep_params
        assert "include" not in grep_params
        assert "context" not in grep_params
        assert "timeout" not in glob_params
        assert "timeout" in wait_params
        assert "timeout" in execute_params

    def test_grep_default_returns_content_with_line_numbers(self, file_tool, tmp_dir):
        Path(tmp_dir, "a.txt").write_text("hello world\n")
        Path(tmp_dir, "b.txt").write_text("goodbye world\n")
        Path(tmp_dir, "c.txt").write_text("nothing here\n")
        result = asyncio.run(file_tool.grep("hello", tmp_dir))
        assert "a.txt" in result
        assert "hello world" in result, "default mode must include matched line content"
        assert "c.txt" not in result

    def test_grep_long_line_returns_bounded_context_with_position(self, file_tool, tmp_dir):
        long_line = "A" * 5000 + '"timeout": 30' + "B" * 5000
        Path(tmp_dir, "data.jsonl").write_text(long_line + "\n")
        result = asyncio.run(file_tool.grep(r'"timeout": 30', tmp_dir))
        assert len(result) < 1000
        assert '"timeout": 30' in result
        assert "line_len=10013" in result
        assert "col=5001" in result

    def test_grep_fallback_long_line_matches_rg_bounded_format(self, file_tool, tmp_dir):
        long_line = "A" * 5000 + '"timeout": 30' + "B" * 5000
        Path(tmp_dir, "data.jsonl").write_text(long_line + "\n")
        with patch("agentica.tools.builtin.file_tool.shutil.which", return_value=None):
            result = asyncio.run(file_tool.grep(r'"timeout": 30', tmp_dir))
        assert len(result) < 1000
        assert '"timeout": 30' in result
        assert "line_len=10013" in result
        assert "col=5001" in result

    async def test_grep_timeout_reports_matches_found_before_it(self, file_tool, tmp_dir):
        """Preload a match so the timeout measures a stalled walk, not process startup."""
        process = BlockingSubprocess()
        process.stdout = asyncio.StreamReader()
        process.stdout.feed_data(f"{tmp_dir}/data/sample.py:12:1:def stratified_sample(rows):\n".encode())
        with patch("agentica.tools.builtin.file_tool.shutil.which", return_value="rg"), \
             patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)), \
             patch("agentica.tools.builtin.file_tool.terminate_subprocess", new=AsyncMock()) as cleanup, \
             patch("agentica.tools.builtin.file_tool._GREP_TIMEOUT", 0.05):
            with pytest.raises(TimeoutError) as exc:
                await file_tool.grep("def stratified_sample", tmp_dir, limit=3)
        cleanup.assert_awaited_once_with(process)
        message = str(exc.value)
        assert "the search is incomplete" in message
        assert "sample.py:12:" in message and "def stratified_sample(rows)" in message
        assert message.endswith("Narrow `path`.")

    def test_format_rg_output_does_not_treat_time_as_line_number(self):
        from agentica.tools.builtin.file_tool import _format_rg_output

        content = "A" * 3000 + '{"timeout": 30, "ts": "12:30:45"}' + "B" * 3000
        raw = f"/tmp/data.jsonl:1:{content}"
        out = _format_rg_output(raw, r'"timeout": 30')
        assert out.startswith("/tmp/data.jsonl:1: col=")
        assert '"timeout": 30' in out
        assert f"line_len={len(content)}" in out
        assert "12:30: col=" not in out

    def test_format_rg_output_uses_column_when_rg_provides_it(self):
        from agentica.tools.builtin.file_tool import _format_rg_output

        content = "A" * 3000 + '{"timeout": 30, "ts": "12:30:45"}' + "B" * 3000
        raw = f"/tmp/data.jsonl:1:3001:{content}"
        out = _format_rg_output(raw, r'"timeout": 30', with_column=True)
        assert out.startswith("/tmp/data.jsonl:1: col=3001")
        assert '"timeout": 30' in out
        assert f"line_len={len(content)}" in out

    def test_grep_long_line_with_timestamp_keeps_match_window(self, file_tool, tmp_dir):
        payload = '{"timeout": 30, "ts": "12:30:45"}'
        long_line = "A" * 3000 + payload + "B" * 3000
        Path(tmp_dir, "data.jsonl").write_text(long_line + "\n")
        result = asyncio.run(file_tool.grep(r'"timeout": 30', tmp_dir))
        assert "data.jsonl:1: col=" in result
        assert '"timeout": 30' in result
        assert f"line_len={len(long_line)}" in result
        assert "12:30: col=" not in result

    def test_grep_short_line_stays_file_line_content(self, file_tool, tmp_dir):
        Path(tmp_dir, "log.txt").write_text("hello 12:30:45 timeout\n")
        result = asyncio.run(file_tool.grep("hello", tmp_dir))
        assert "col=" not in result
        assert "line_len=" not in result
        assert "hello 12:30:45 timeout" in result

    def test_grep_line_past_stream_buffer_still_returns(self, file_tool, tmp_dir):
        """A line longer than asyncio's 64 KiB stream buffer must not abort grep.

        Regression: `StreamReader.readline()` raised "Separator is found, but
        chunk is longer than limit" and the whole call failed, which the caller
        could not tell apart from "no matches".
        """
        long_line = "A" * 80000 + "NEEDLE_ALPHA" + "B" * 80000
        Path(tmp_dir, "big.jsonl").write_text(long_line + "\n")
        result = asyncio.run(file_tool.grep("NEEDLE_ALPHA", tmp_dir))
        assert "NEEDLE_ALPHA" in result
        assert f"line_len={len(long_line)}" in result
        assert "col=80001" in result

    def test_grep_long_line_does_not_hide_other_matches(self, file_tool, tmp_dir):
        """One oversized line must not take the rest of the file down with it."""
        Path(tmp_dir, "mixed.jsonl").write_text(
            "X" * 100000 + "NEEDLE_ALPHA\n" + "tiny NEEDLE_BETA\n"
        )
        result = asyncio.run(file_tool.grep("NEEDLE_", tmp_dir))
        assert "NEEDLE_ALPHA" in result
        assert "NEEDLE_BETA" in result, "short match lost to the long line"

    def test_grep_non_ascii_long_line_window_contains_match(self, file_tool, tmp_dir):
        """rg --column counts bytes; windows are cut with string slicing.

        Regression: the byte offset was used as a character index, so on a CJK
        line `col` overshot past `line_len` and the window never showed the
        match.
        """
        pad = "中文填充" * 800
        line = pad + "NEEDLE_DIR" + pad
        Path(tmp_dir, "cjk.txt").write_text(line + "\n", encoding="utf-8")
        result = asyncio.run(file_tool.grep("NEEDLE_DIR", tmp_dir))
        assert "NEEDLE_DIR" in result, "match not inside the reported window"
        assert f"col={len(pad) + 1}," in result
        assert f"line_len={len(line)}" in result

    def test_grep_single_file_and_directory_modes_agree(self, file_tool, tmp_dir):
        """Searching a file directly and via its directory must report the same
        path, line, and column. rg omits the filename for a single file, which
        used to shift the whole prefix by one field."""
        pad = "中文填充" * 800
        fp = Path(tmp_dir, "cjk.txt")
        fp.write_text(pad + "NEEDLE_DIR" + pad + "\n", encoding="utf-8")
        direct = asyncio.run(file_tool.grep("NEEDLE_DIR", str(fp)))
        via_dir = asyncio.run(file_tool.grep("NEEDLE_DIR", tmp_dir))
        assert direct == via_dir
        # Inside the work dir the path is reported relative, not absolute.
        assert direct.startswith("cjk.txt:1:")

    def test_grep_single_file_long_line_reports_real_line_number(self, file_tool, tmp_dir):
        """The match is on line 2; the column must not be reported as the line."""
        fp = Path(tmp_dir, "long.txt")
        fp.write_text("short\n" + "A" * 3000 + "NEEDLE" + "B" * 3000 + "\n")
        result = asyncio.run(file_tool.grep("NEEDLE", str(fp)))
        assert result.startswith("long.txt:2: col=3001,")

    def test_grep_window_width_same_with_and_without_rg_column(self):
        """rg locates the match, Python measures its width: both paths must
        produce the identical window, not one clipped to a single char."""
        from agentica.tools.builtin.file_tool import _format_grep_match

        content = "A" * 3000 + '"timeout": 30' + "B" * 3000
        from_python = _format_grep_match("f.jsonl", 1, content, r'"timeout": 30')
        from_rg = _format_grep_match(
            "f.jsonl", 1, content, r'"timeout": 30', start=3000,
        )
        assert from_python == from_rg
        assert '"timeout": 30' in from_rg

    def test_char_col_from_byte_col_edges(self):
        from agentica.tools.builtin.file_tool import _char_col_from_byte_col

        cjk = "中" * 10
        assert _char_col_from_byte_col(cjk, 1) == 1
        assert _char_col_from_byte_col(cjk, 4) == 2
        assert _char_col_from_byte_col(cjk, 3) == 1  # mid-codepoint, clamps back
        assert _char_col_from_byte_col(cjk, 10 ** 9) == len(cjk) + 1
        assert all(_char_col_from_byte_col("abcdef", i) == i for i in range(1, 7))

    def test_grep_paths_inside_work_dir_are_relative(self, file_tool, tmp_dir):
        """rg is handed an absolute root, so every match line repeated it.

        On a wide search that prefix was ~30% of the output, re-billed on every
        turn the result stayed in context.
        """
        Path(tmp_dir, "a.py").write_text("hit here\n")
        sub = Path(tmp_dir, "pkg")
        sub.mkdir()
        Path(sub, "b.py").write_text("hit there\n")
        result = asyncio.run(file_tool.grep("hit", tmp_dir))
        assert "a.py:1:hit here" in result
        assert "pkg/b.py:1:hit there" in result
        assert tmp_dir not in result, "absolute work-dir prefix still emitted"

    def test_grep_paths_outside_work_dir_stay_absolute(self, file_tool, tmp_dir, tmp_path):
        """A relative path would be unusable: the model must be able to feed the
        result straight back to read_file."""
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        (outside / "c.py").write_text("hit outside\n")
        result = asyncio.run(file_tool.grep("hit", str(outside)))
        assert str(outside / "c.py") in result
        assert ".." not in result, "escaped the root as a ../ path"

    def test_grep_relative_paths_round_trip_through_read_file(self, file_tool, tmp_dir):
        """What grep prints must be openable as-is."""
        Path(tmp_dir, "pkg").mkdir()
        Path(tmp_dir, "pkg", "d.py").write_text("needle line\n")
        result = asyncio.run(file_tool.grep("needle", tmp_dir))
        reported = result.split(":")[0]
        assert reported == "pkg/d.py"
        back = asyncio.run(file_tool.read_file(reported))
        assert "needle line" in str(back)

    def test_grep_fallback_also_relativizes(self, file_tool, tmp_dir):
        """The pure-Python path must not disagree with rg on path shape."""
        Path(tmp_dir, "e.py").write_text("hit fallback\n")
        with patch("agentica.tools.builtin.file_tool.shutil.which", return_value=None):
            result = asyncio.run(file_tool.grep("hit", tmp_dir))
        assert "e.py:1:hit fallback" in result
        assert tmp_dir not in result

    def test_relativize_keeps_sibling_directories_absolute(self):
        """A plain string prefix-strip would mangle ``<root>-other/``."""
        from agentica.tools.builtin.file_tool import _relativize

        root = Path("/work/proj")
        assert _relativize("/work/proj/a/b.py", root) == "a/b.py"
        assert _relativize("/work/proj-other/b.py", root) == "/work/proj-other/b.py"
        assert _relativize("/elsewhere/b.py", root) == "/elsewhere/b.py"
        assert _relativize("", root) == ""

    def test_read_rg_line_handles_any_line_length(self):
        """Lines past asyncio's 64 KiB stream buffer must be read, not raise."""
        from agentica.tools.builtin.file_tool import _read_rg_line

        async def run():
            reader = asyncio.StreamReader(limit=64 * 1024)
            reader.feed_data(b"X" * 200000 + b"\n" + b"tail\n")
            reader.feed_eof()
            first = await _read_rg_line(reader)
            second = await _read_rg_line(reader)
            third = await _read_rg_line(reader)
            return first, second, third

        first, second, third = asyncio.run(run())
        assert len(first) == 200001 and first.endswith(b"\n")
        assert second == b"tail\n", "long line must not swallow the next one"
        assert third == b"", "EOF must still be reported as empty bytes"

    def test_read_rg_line_eof_without_trailing_newline(self):
        from agentica.tools.builtin.file_tool import _read_rg_line

        async def run():
            reader = asyncio.StreamReader(limit=64 * 1024)
            reader.feed_data(b"Y" * 100000)
            reader.feed_eof()
            return await _read_rg_line(reader), await _read_rg_line(reader)

        line, after = asyncio.run(run())
        assert len(line) == 100000
        assert after == b""

    def test_read_rg_line_bounds_a_newline_free_file(self):
        """No newline anywhere must not buffer the whole file into memory."""
        from agentica.tools.builtin import file_tool as ft

        async def run():
            reader = asyncio.StreamReader(limit=64 * 1024)
            reader.feed_data(b"Z" * 500000 + b"\n" + b"after\n")
            reader.feed_eof()
            return await ft._read_rg_line(reader), await ft._read_rg_line(reader)

        with patch.object(ft, "_RG_MAX_LINE_BYTES", 100000):
            line, following = asyncio.run(run())
        assert len(line) <= 100001, "accumulator ignored its ceiling"
        assert line.endswith(b"\n"), "truncated line must stay newline-terminated"
        assert following == b"after\n", "truncation must not eat the next line"

    def test_grep_content_mode(self, file_tool, tmp_dir):
        Path(tmp_dir, "code.py").write_text("def foo():\n    pass\ndef bar():\n    pass\n")
        result = asyncio.run(file_tool.grep("def", tmp_dir))
        assert "def foo" in result
        assert "def bar" in result

    def test_grep_content_limit_is_global_across_files(self, file_tool, tmp_dir):
        """limit is a total line cap, not per-file --max-count."""
        for name in ("a.py", "b.py", "c.py"):
            Path(tmp_dir, name).write_text("HIT one\nHIT two\nHIT three\n")
        result = asyncio.run(
            file_tool.grep("HIT", tmp_dir, limit=4)
        )
        hits = [ln for ln in result.splitlines() if "HIT" in ln]
        assert len(hits) == 4

    def test_grep_content_limit_caps_within_one_file(self, file_tool, tmp_dir):
        """The global cap binds within a single file too — exactly `limit`
        lines, not limit-per-file."""
        Path(tmp_dir, "many.py").write_text("HIT\n" * 10)
        result = asyncio.run(
            file_tool.grep("HIT", tmp_dir, limit=3)
        )
        hits = [ln for ln in result.splitlines() if "HIT" in ln]
        assert len(hits) == 3

    def test_collect_rg_output_kills_process_at_limit(self):
        """limit is an I/O bound: stop reading and reap rg, don't buffer the rest."""
        from agentica.tools.builtin.file_tool import _collect_rg_output

        class _Stdout:
            def __init__(self, lines):
                self._lines = list(lines)
                self.reads = 0

            async def readuntil(self, sep=b"\n"):
                self.reads += 1
                if not self._lines:
                    raise asyncio.IncompleteReadError(b"", None)
                return self._lines.pop(0)

        class _Proc:
            def __init__(self):
                self.stdout = _Stdout([b"a\n", b"b\n", b"c\n", b"d\n", b"e\n"])
                self.stderr = None
                self.returncode = None
                self.waited = False

            async def wait(self):
                self.waited = True
                self.returncode = 0

        proc = _Proc()
        killed = []

        async def fake_term(p, **kwargs):
            killed.append(p)
            p.returncode = -9

        async def run():
            with patch(
                "agentica.tools.builtin.file_tool.terminate_subprocess",
                fake_term,
            ):
                return await _collect_rg_output(proc, 2)

        stdout, stderr, hit_cap = asyncio.run(run())
        assert hit_cap is True
        assert stdout == b"a\nb\n"
        assert stderr == b""
        assert killed == [proc]
        # 2 payload lines + 1 lookahead line that proves the tree kept going
        assert proc.stdout.reads == 3
        assert proc.waited is False

    def test_collect_rg_output_exact_boundary_no_false_cap(self):
        """A tree with exactly `limit` matches must not report truncation:
        EOF arrives before the lookahead line, so hit_cap stays False and the
        process is waited, not killed."""
        from agentica.tools.builtin.file_tool import _collect_rg_output

        class _Stdout:
            def __init__(self, lines):
                self._lines = list(lines)

            async def readuntil(self, sep=b"\n"):
                if not self._lines:
                    raise asyncio.IncompleteReadError(b"", None)
                return self._lines.pop(0)

        class _Proc:
            class _Stderr:
                async def read(self):
                    return b""

            def __init__(self):
                self.stdout = _Stdout([b"a\n", b"b\n"])
                self.stderr = self._Stderr()
                self.returncode = None
                self.waited = False

            async def wait(self):
                self.waited = True
                self.returncode = 0

        proc = _Proc()

        async def run():
            return await _collect_rg_output(proc, 2)

        stdout, _stderr, hit_cap = asyncio.run(run())
        assert hit_cap is False
        assert stdout == b"a\nb\n"
        assert proc.waited is True
        assert proc.returncode == 0

    def test_grep_timeout_does_not_forbid_execute(self, file_tool):
        doc = BuiltinFileTool.grep.__doc__ or ""
        assert "switch to execute" not in doc

    def test_grep_no_matches(self, file_tool, tmp_dir):
        Path(tmp_dir, "empty.txt").write_text("nothing\n")
        result = asyncio.run(file_tool.grep("zzzzz", tmp_dir))
        assert "No matches" in result

    def test_grep_nonexistent_path(self, file_tool):
        with pytest.raises(FileNotFoundError, match="Path not found"):
            asyncio.run(file_tool.grep("test", "/nonexistent_xyz"))

    def test_grep_accepts_file_path(self, file_tool, tmp_dir):
        fp = Path(tmp_dir, "single.py")
        fp.write_text("gate_passed = True\n")
        result = asyncio.run(file_tool.grep("gate_passed", str(fp)))
        assert "gate_passed = True" in result

    def test_grep_fallback_accepts_file_path(self, file_tool, tmp_dir):
        fp = Path(tmp_dir, "single.py")
        fp.write_text("commit_pass = True\n")
        with patch("agentica.tools.builtin.file_tool.shutil.which", return_value=None):
            result = asyncio.run(file_tool.grep("commit_pass", str(fp)))
        assert "commit_pass = True" in result

    def test_grep_reports_incomplete_on_unreadable_subdir(self, file_tool, tmp_dir):
        if os.geteuid() == 0:
            pytest.skip("root bypasses chmod 000 permissions")
        Path(tmp_dir, "ok.py").write_text("needle_token = 1\n")
        locked = Path(tmp_dir, "locked")
        locked.mkdir()
        Path(locked, "secret.py").write_text("needle_token = 2\n")
        os.chmod(locked, 0o000)
        try:
            rg_result = asyncio.run(file_tool.grep("needle_token", tmp_dir))
            with patch("agentica.tools.builtin.file_tool.shutil.which", return_value=None):
                fb_result = asyncio.run(file_tool.grep("needle_token", tmp_dir))
        finally:
            os.chmod(locked, 0o755)
        assert "ok.py" in rg_result
        assert "[search incomplete:" in rg_result
        assert "ok.py" in fb_result
        assert "[search incomplete:" in fb_result

    def test_grep_manages_own_timeout(self, file_tool):
        """grep must self-limit so the outer 120s executor wrapper is skipped."""
        from agentica.tools.builtin.file_tool import _GREP_TIMEOUT
        fn = file_tool.functions["grep"]
        assert fn.manages_own_timeout is True
        assert _GREP_TIMEOUT == 20

    def test_grep_fallback_times_out(self, tmp_dir):
        """When rg is unavailable, the pure-Python fallback still hard-times-out
        instead of running up to the outer 120s executor limit."""
        import time as _time
        tool = BuiltinFileTool(work_dir=tmp_dir)

        # Slow sync fallback worker; the real _run_grep_fallback wraps it with
        # asyncio.wait_for, so the timeout fires well before this returns.
        def slow_worker(*args, **kwargs):
            _time.sleep(0.2)
            return "should not reach"
        tool._grep_fallback = slow_worker

        with patch("agentica.tools.builtin.file_tool.shutil.which", return_value=None), \
             patch("agentica.tools.builtin.file_tool._GREP_TIMEOUT", 0.05):
            with pytest.raises(TimeoutError, match=r"Narrow `path`"):
                asyncio.run(tool.grep("x", str(tmp_dir)))

    def test_grep_default_timeout_still_bounds(self, tmp_dir):
        """When no timeout arg is passed, the module default still bounds the
        search (a timeout must always be set — bad disk / regex hang)."""
        import time as _time
        tool = BuiltinFileTool(work_dir=tmp_dir)

        def slow_worker(*args, **kwargs):
            _time.sleep(0.2)
            return "should not reach"
        tool._grep_fallback = slow_worker

        with patch("agentica.tools.builtin.file_tool._GREP_TIMEOUT", 0.05), \
             patch("agentica.tools.builtin.file_tool.shutil.which", return_value=None):
            with pytest.raises(TimeoutError, match=r"grep timed out after 0.05 seconds"):
                asyncio.run(tool.grep("x", str(tmp_dir)))

    def test_grep_cancellation_cleans_up_subprocess(self, tmp_dir):
        async def cancel_running_grep():
            process = BlockingSubprocess()
            cleanup = AsyncMock()
            with patch(
                "agentica.tools.builtin.file_tool.asyncio.create_subprocess_exec",
                new=AsyncMock(return_value=process),
            ), patch(
                "agentica.tools.builtin.file_tool.terminate_subprocess",
                cleanup,
            ), patch(
                "agentica.tools.builtin.file_tool.shutil.which",
                return_value="/usr/bin/rg",
            ):
                tool = BuiltinFileTool(work_dir=tmp_dir)
                task = asyncio.create_task(tool.grep("needle", str(tmp_dir)))
                await process.started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            cleanup.assert_awaited_once_with(process)

        asyncio.run(cancel_running_grep())



class TestFileToolRegistrationGuard:
    """End-to-end guard: every BuiltinFileTool function must be visible in
    the final tool schema sent to the LLM.

    This test exists because a past bug placed self.register() calls outside
    __init__(), causing read_file / glob to silently disappear from the
    model's tool list while execute remained available — the model then fell
    back to shell commands.
    """

    EXPECTED_FUNCTIONS = {"read_file", "write_file",
                          "apply_patch", "glob", "grep"}

    def test_file_tool_functions_in_tool_dict(self):
        """Tool.functions dict must contain all file operations after init."""
        tool = BuiltinFileTool(work_dir="/tmp")
        registered = set(tool.functions.keys())
        missing = self.EXPECTED_FUNCTIONS - registered
        assert not missing, f"Functions missing from Tool.functions: {missing}"

    def test_file_tool_functions_reach_model_api_schema(self):
        """After Agent.update_model(), every file function must appear in
        Model.get_tools_for_api() — the payload actually sent to the LLM."""
        from agentica.agent import Agent
        from agentica.model.openai import OpenAIChat

        file_tool = BuiltinFileTool(work_dir="/tmp")
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
            tools=[file_tool],
        )
        agent.update_model()

        api_tools = agent.model.get_tools_for_api()
        api_names = {t["function"]["name"] for t in api_tools}
        missing = self.EXPECTED_FUNCTIONS - api_names
        assert not missing, (
            f"Functions missing from Model.get_tools_for_api(): {missing}. "
            f"Likely cause: self.register() not called in __init__."
        )
        by_name = {
            t["function"]["name"]: t["function"]["parameters"]["properties"]
            for t in api_tools
        }
        assert "timeout" not in by_name["grep"]
        assert "multiline" not in by_name["grep"]
        assert "context" not in by_name["grep"]
        assert "timeout" not in by_name["glob"]
        assert "work_dir" in by_name["read_file"]
        assert "work_dir" in by_name["write_file"]
        assert "work_dir" in by_name["apply_patch"]
        assert "work_dir" in by_name["glob"]
        assert "work_dir" in by_name["grep"]
        assert "path" in by_name["glob"]
        assert "path" in by_name["grep"]

    def test_auto_mode_schema_does_not_include_request_path_access(self):
        from agentica.agent import Agent
        from agentica.agent.config import ToolConfig
        from agentica.model.openai import OpenAIChat

        file_tool = BuiltinFileTool(work_dir="/tmp")
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
            tools=[file_tool],
            tool_config=ToolConfig(permission_mode="auto"),
        )
        agent.update_model()
        api_names = {t["function"]["name"] for t in agent.model.get_tools_for_api()}
        assert "request_path_access" not in api_names
        assert "ls" not in api_names
        assert "edit_file" not in api_names
        assert "write_file" in api_names


class TestPerCallWorkDir:
    """Isolation is a directory on the call, not a session move."""

    def test_read_write_resolve_against_the_call_directory(self, tmp_dir, tmp_path):
        session = Path(tmp_dir)
        other = tmp_path / "other"
        other.mkdir()
        (other / "note.txt").write_text("from-other\n")
        tool = BuiltinFileTool(work_dir=str(session))

        out = asyncio.run(tool.read_file("note.txt", work_dir=str(other)))
        assert "from-other" in out

        asyncio.run(tool.write_file("wrote.txt", "landed\n", work_dir=str(other)))
        assert (other / "wrote.txt").read_text() == "landed\n"
        assert not (session / "wrote.txt").exists()
        assert not (session / "note.txt").exists()

    def test_apply_patch_writes_in_the_call_directory(self, tmp_dir, tmp_path):
        session = Path(tmp_dir)
        other = tmp_path / "other"
        other.mkdir()
        (other / "edit.txt").write_text("hello world\n")
        tool = BuiltinFileTool(work_dir=str(session))

        asyncio.run(tool.apply_patch(
            "*** Begin Patch\n"
            "*** Update File: edit.txt\n"
            "@@\n"
            "-hello world\n"
            "+hello agentica\n"
            "*** End Patch",
            work_dir=str(other),
        ))
        assert (other / "edit.txt").read_text() == "hello agentica\n"
        assert not (session / "edit.txt").exists()

    @staticmethod
    def _sandboxed(session, monkeypatch, *, repo=((), ())):
        """A sandboxed tool where temp is not writable, so ``tmp_path`` is outside.

        Every fixture lives under ``tmp_path``; with the temp roots and package
        caches switched off, a directory there is writable only through the
        rule under test. ``repo`` stands in for what git reports.
        """
        from agentica.agent.config import SandboxConfig
        from agentica.tools.builtin import file_tool as file_tool_mod

        monkeypatch.setattr(file_tool_mod, "writable_temp_roots", lambda: ())
        monkeypatch.setattr(file_tool_mod, "cache_roots", lambda: ())
        monkeypatch.setattr(file_tool_mod, "repository_paths", lambda _root: repo)
        return BuiltinFileTool(
            work_dir=str(session),
            sandbox_config=SandboxConfig(enabled=True, writable_dirs=[str(session)]),
        )

    def test_a_call_work_dir_does_not_make_a_directory_writable(self, tmp_path, monkeypatch):
        """``work_dir`` picks where a relative path resolves; it grants nothing.

        Passing an outside directory as ``work_dir`` used to add it to the
        writable roots, so one string from the model unlocked any existing
        directory. The same write by absolute path was already refused.
        """
        session, outside = tmp_path / "session", tmp_path / "outside"
        session.mkdir()
        outside.mkdir()
        (outside / "edit.txt").write_text("hello\n")
        tool = self._sandboxed(session, monkeypatch)

        with pytest.raises(PermissionError, match="not allowed"):
            asyncio.run(tool.write_file("x.txt", "no\n", work_dir=str(outside)))
        with pytest.raises(PermissionError, match="not allowed"):
            asyncio.run(tool.write_file(str(outside / "x.txt"), "no\n"))
        with pytest.raises(PermissionError, match="not allowed"):
            asyncio.run(tool.apply_patch(
                "*** Begin Patch\n*** Update File: edit.txt\n@@\n-hello\n+bye\n*** End Patch",
                work_dir=str(outside),
            ))
        assert not (outside / "x.txt").exists()
        assert (outside / "edit.txt").read_text() == "hello\n"

    def test_a_worktree_of_the_session_repository_is_writable(self, tmp_path, monkeypatch):
        """The checkouts ``execute``'s OS sandbox may write, ``write_file`` may too."""
        session, tree, plain = tmp_path / "repo", tmp_path / "tree", tmp_path / "plain"
        for path in (session, tree, plain):
            path.mkdir()
        tool = self._sandboxed(session, monkeypatch, repo=((str(tree.resolve()),), ()))

        asyncio.run(tool.write_file("in-tree.txt", "yes\n", work_dir=str(tree)))
        assert (tree / "in-tree.txt").read_text() == "yes\n"
        # A sibling that is no worktree stays refused.
        with pytest.raises(PermissionError, match="not allowed"):
            asyncio.run(tool.write_file("x.txt", "no\n", work_dir=str(plain)))

    def test_git_hooks_and_config_are_refused_inside_the_session(self, tmp_path, monkeypatch):
        """A hook written by the model runs as the user at the next ``git commit``.

        ``execute``'s OS sandbox keeps ``<git dir>/hooks`` and ``config``
        read-only; the file tools refused nothing there, inside the session
        directory, so a sandboxed agent could plant code that runs unsandboxed.
        """
        session = tmp_path / "repo"
        git_dir = session / ".git"
        (git_dir / "hooks").mkdir(parents=True)
        (git_dir / "config").write_text("[core]\n")
        protected = (str((git_dir / "hooks").resolve()), str((git_dir / "config").resolve()))
        tool = self._sandboxed(session, monkeypatch, repo=((str(git_dir.resolve()),), protected))

        with pytest.raises(PermissionError, match="not allowed"):
            asyncio.run(tool.write_file(".git/hooks/pre-commit", "#!/bin/sh\n"))
        with pytest.raises(PermissionError, match="not allowed"):
            asyncio.run(tool.write_file(".git/config", "[core]\n\thooksPath = /tmp\n"))
        assert not (git_dir / "hooks" / "pre-commit").exists()
        assert (git_dir / "config").read_text() == "[core]\n"
        # The rest of the repository and the git dir itself stay writable.
        asyncio.run(tool.write_file("src/a.py", "ok\n"))
        asyncio.run(tool.write_file(".git/info-scratch", "ok\n"))

    def test_apply_patch_reads_the_repository_once_per_call(self, tmp_path, monkeypatch):
        """Write validation used to run git once per patched file."""
        session = tmp_path / "repo"
        session.mkdir()
        for name in ("a.txt", "b.txt", "c.txt"):
            (session / name).write_text("x\n")
        tool = self._sandboxed(session, monkeypatch)
        from agentica.tools.builtin import file_tool as file_tool_mod

        calls = []
        monkeypatch.setattr(file_tool_mod, "repository_paths", lambda root: calls.append(root) or ((), ()))
        patch = "*** Begin Patch\n" + "".join(
            f"*** Update File: {name}\n@@\n-x\n+y\n" for name in ("a.txt", "b.txt", "c.txt")
        ) + "*** End Patch"
        asyncio.run(tool.apply_patch(patch))
        assert (session / "c.txt").read_text() == "y\n"
        assert len(calls) == 1

    def test_a_doubled_worktree_prefix_is_named_not_guessed(self, tmp_dir):
        """Relative paths resolve against ``work_dir`` only; the error shows the other reading."""
        session = Path(tmp_dir)
        tree = session / ".worktrees" / "feat"
        (tree / "docs").mkdir(parents=True)
        (tree / "docs" / "a.md").write_text("tree\n")
        tool = BuiltinFileTool(work_dir=str(session))

        with pytest.raises(FileNotFoundError) as err:
            asyncio.run(tool.read_file(".worktrees/feat/docs/a.md", work_dir=".worktrees/feat"))
        message = str(err.value)
        assert "File not found: .worktrees/feat/docs/a.md" in message
        assert "Resolved path:" not in message
        assert "Nearest existing parent:" not in message
        assert f"exists: {tree / 'docs' / 'a.md'}" in message

    def test_sandbox_keeps_the_platform_temp_dirs_writable(self, tmp_dir):
        """dsh parity: a scratch file in the temp area needs no escalation."""
        from agentica.agent.config import SandboxConfig
        from agentica.tools.os_sandbox import writable_temp_roots

        tool = BuiltinFileTool(
            work_dir=tmp_dir,
            sandbox_config=SandboxConfig(enabled=True, writable_dirs=[tmp_dir]),
        )
        target = Path(writable_temp_roots()[0]) / f"agentica-scratch-{os.getpid()}.txt"
        try:
            asyncio.run(tool.write_file(str(target), "scratch\n"))
            assert target.read_text() == "scratch\n"
        finally:
            target.unlink(missing_ok=True)

    def test_missing_work_dir_names_the_directory(self, tmp_dir, tmp_path):
        gone = tmp_path / "gone"
        tool = BuiltinFileTool(work_dir=str(tmp_dir))
        with pytest.raises(FileNotFoundError) as err:
            asyncio.run(tool.read_file("a.txt", work_dir=str(gone)))
        assert str(err.value) == f"work_dir is not a directory: {gone}"

    def test_grep_and_glob_accept_work_dir(self, tmp_dir):
        session = Path(tmp_dir)
        wt = session / ".worktrees" / "sub"
        (wt / "pkg").mkdir(parents=True)
        (wt / "pkg" / "mod.py").write_text("NEEDLE = 42\n")
        tool = BuiltinFileTool(work_dir=str(session))

        glob_out = asyncio.run(tool.glob("**/*.py", path="pkg", work_dir=str(wt)))
        assert "mod.py" in glob_out

        grep_out = asyncio.run(tool.grep("NEEDLE", path="pkg", work_dir=str(wt)))
        assert "pkg/mod.py:1:" in grep_out
        assert "NEEDLE = 42" in grep_out

