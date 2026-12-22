# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Unit tests for V4A apply_diff / parse_patch_envelope.
"""
import os
import sys
import unittest
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentica.tools.patch import apply_diff, parse_patch_envelope


class TestApplyDiff(unittest.TestCase):
    """Test cases for the apply_diff function."""

    def test_create_mode_simple(self):
        """Test creating a new file with V4A create mode."""
        diff = "+line1\n+line2\n+line3"
        result = apply_diff("", diff, mode="create")
        self.assertEqual(result, "line1\nline2\nline3\n")

    def test_create_mode_with_code(self):
        """Test creating a Python file with V4A create mode."""
        diff = (
            "+def hello():\n"
            '+    print("Hello, World!")\n'
            "+\n"
            '+if __name__ == "__main__":\n'
            "+    hello()"
        )
        result = apply_diff("", diff, mode="create")
        expected = (
            "def hello():\n"
            '    print("Hello, World!")\n'
            "\n"
            'if __name__ == "__main__":\n'
            "    hello()\n"
        )
        self.assertEqual(result, expected)

    def test_update_mode_simple_replace(self):
        """Test simple line replacement."""
        original = 'def hello():\n    print("Hello")\n\ndef world():\n    print("World")'
        diff = '@@\n def hello():\n-    print("Hello")\n+    print("Hello, Universe!")'

        result = apply_diff(original, diff, mode="default")
        self.assertIn('print("Hello, Universe!")', result)
        self.assertIn("def world():", result)

    def test_update_mode_add_lines(self):
        """Test adding new lines."""
        original = "class Calculator:\n    def add(self, a, b):\n        return a + b"
        diff = (
            "@@\n"
            " class Calculator:\n"
            "     def add(self, a, b):\n"
            "-        return a + b\n"
            "+        # Add two numbers\n"
            "+        result = a + b\n"
            "+        return result"
        )

        result = apply_diff(original, diff, mode="default")
        self.assertIn("# Add two numbers", result)
        self.assertIn("result = a + b", result)

    def test_update_mode_delete_lines(self):
        """Test deleting lines."""
        original = "def func():\n    # This is a comment\n    # Another comment\n    return 42"
        diff = (
            "@@\n"
            " def func():\n"
            "-    # This is a comment\n"
            "-    # Another comment\n"
            "     return 42"
        )

        result = apply_diff(original, diff, mode="default")
        self.assertNotIn("# This is a comment", result)
        self.assertIn("return 42", result)

    def test_trailing_whitespace_mismatch_still_applies(self):
        original = "def hello():   \n    print('hi')"
        diff = "@@\n def hello():\n-    print('hi')\n+    print('hello')"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "def hello():   \n    print('hello')")

    def test_typographic_quotes_are_normalised(self):
        original = "title = \u201ckeep\u201d\nvalue = \u2018old\u2019"
        diff = "@@\n title = \"keep\"\n-value = 'old'\n+value = 'new'"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "title = \u201ckeep\u201d\nvalue = 'new'")

    def test_typographic_quote_mismatch_applies_to_the_first_match(self):
        original = "value = \u2018old\u2019\nseparator\nvalue = \u2018old\u2019"
        diff = "@@\n-value = 'old'\n+value = 'new'"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "value = 'new'\nseparator\nvalue = \u2018old\u2019")

    def test_indentation_mismatch_is_still_refused(self):
        """A block that only matches once both sides are trimmed would write
        the patch's own indentation into the file, so indentation must match."""
        original = "def update():\n    value = \u2018old\u2019"
        diff = "@@\n-value = 'old'\n+value = 'new'"

        with self.assertRaisesRegex(ValueError, "Hunk 1: expected lines not found"):
            apply_diff(original, diff, mode="default")

        self.assertEqual(original, "def update():\n    value = \u2018old\u2019")

    def test_trailing_whitespace_on_a_deleted_line_applies(self):
        original = "value = \u2018old\u2019   "
        diff = "@@\n-value = 'old'\n+value = 'new'"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "value = 'new'")

    def test_crlf_file_context_matches(self):
        original = "def f():\r\n    return 1\r\n"
        diff = "@@\n def f():\n-    return 1\n+    return 2"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "def f():\r\n    return 2\r\n")

    def test_create_mode_empty_diff_returns_empty_string(self):
        self.assertEqual(apply_diff("", "", mode="create"), "")

    def test_eof_anchor_targets_final_match_when_file_ends_with_newline(self):
        original = "return 0\nother()\nreturn 0\n"
        diff = "@@\n return 0\n+print('done')\n*** End of File"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "return 0\nother()\nreturn 0\nprint('done')\n")

    def test_eof_pure_insert_preserves_trailing_newline(self):
        original = "a\nb\n"
        diff = "@@\n+c\n*** End of File"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "a\nb\nc\n")

    def test_reports_all_missing_hunks_in_one_file(self):
        original = "FIRST = 1\nMIDDLE = True\nSECOND = 2"
        diff = (
            "@@\n"
            "-STALE_FIRST = 1\n"
            "+FIRST = 10\n"
            "@@\n"
            "-STALE_SECOND = 2\n"
            "+SECOND = 20"
        )

        with self.assertRaises(ValueError) as exc:
            apply_diff(original, diff, mode="default")

        message = str(exc.exception)
        self.assertIn("Hunk 1: expected lines not found", message)
        self.assertIn("Hunk 2: expected lines not found", message)
        self.assertIn("STALE_FIRST = 1", message)
        self.assertIn("STALE_SECOND = 2", message)
        self.assertNotIn("Expected context:", message)
        self.assertNotIn("Actual from line", message)
        # The file's own lines are never echoed back.
        self.assertNotIn("MIDDLE", message)

    def test_lines_that_exist_but_not_as_one_block_still_fail(self):
        original = "alpha\nmiddle\ngamma\n"
        diff = "@@\n alpha\n-gamma\n+GAMMA\n"

        with self.assertRaises(ValueError) as exc:
            apply_diff(original, diff, mode="default")

        message = str(exc.exception)
        self.assertIn("Hunk 1: expected lines not found", message)
        self.assertIn("gamma", message)
        self.assertNotIn("middle", message)

    def test_block_found_once_above_the_previous_hunk_is_applied(self):
        """Hunks out of file order: the block is in the file exactly once."""
        original = 'logger = logging.getLogger("m")\n\n\nasync def write():\n    raise err\n'
        diff = (
            "@@\n"
            "     raise err\n"
            "+    retry()\n"
            "@@\n"
            ' logger = logging.getLogger("m")\n'
            "+_RETRIES = 2"
        )

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(
            result,
            'logger = logging.getLogger("m")\n_RETRIES = 2\n\n\n'
            "async def write():\n    raise err\n    retry()\n",
        )

    def test_ambiguous_block_above_the_previous_hunk_still_fails(self):
        original = "a\na\nb\n"
        diff = "@@\n b\n+c\n@@\n a\n+x"

        with self.assertRaisesRegex(ValueError, "Hunk 2: expected lines not found"):
            apply_diff(original, diff, mode="default")

    def test_unprefixed_file_line_is_recovered_as_keep(self):
        original = "def max_matching(n_left, n_right, adj):\n    return 0\n"
        diff = "def max_matching(n_left, n_right, adj):\n-    return 0\n+    return 1"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "def max_matching(n_left, n_right, adj):\n    return 1\n")

    def test_unprefixed_line_not_in_file_stays_malformed(self):
        original = "def foo():\n    return 0\n"
        diff = "this line is not in the file\n-    return 0\n+    return 1"

        with self.assertRaises(ValueError) as exc:
            apply_diff(original, diff, mode="default")

        message = str(exc.exception)
        self.assertIn("Malformed patch", message)
        self.assertIn("this line is not in the file", message)
        self.assertNotIn("expected lines not found", message)

    def test_unprefixed_rstrip_unique_uses_file_bytes(self):
        original = "value = 1   \nkeep = True"
        diff = "value = 1\n-keep = True\n+keep = False"

        result = apply_diff(original, diff, mode="default")
        self.assertEqual(result, "value = 1   \nkeep = False")


class TestParsePatchEnvelope(unittest.TestCase):
    """Tests for strict multi-file patch envelope parsing."""

    def test_parses_multiple_file_operations(self):
        patch = (
            "*** Begin Patch\n"
            "*** Update File: app.py\n"
            "@@\n"
            "-OLD = 1\n"
            "+NEW = 1\n"
            "*** Add File: test_app.py\n"
            "+def test_app():\n"
            "+    pass\n"
            "*** Delete File: obsolete.py\n"
            "*** End Patch"
        )

        operations = parse_patch_envelope(patch)

        self.assertEqual(
            [(op.action, op.path) for op in operations],
            [("update", "app.py"), ("add", "test_app.py"), ("delete", "obsolete.py")],
        )
        self.assertIn("-OLD = 1", operations[0].diff)
        self.assertIn("+def test_app():", operations[1].diff)
        self.assertEqual(operations[2].diff, "")

    def test_rejects_duplicate_file_operations(self):
        patch = (
            "*** Begin Patch\n"
            "*** Update File: app.py\n"
            "@@\n"
            "-a\n"
            "+b\n"
            "*** Delete File: app.py\n"
            "*** End Patch"
        )

        with self.assertRaisesRegex(ValueError, "Duplicate file operation"):
            parse_patch_envelope(patch)

    def test_parses_move_to_under_an_update_file(self):
        operations = parse_patch_envelope(
            "*** Begin Patch\n*** Update File: a.py\n*** Move to: b.py\n@@\n-x\n+y\n*** End Patch"
        )

        self.assertEqual(
            (operations[0].action, operations[0].path, operations[0].move_path),
            ("update", "a.py", "b.py"),
        )
        self.assertEqual(operations[0].diff, "@@\n-x\n+y")

    def test_parses_a_pure_rename_without_a_diff_body(self):
        operations = parse_patch_envelope(
            "*** Begin Patch\n*** Update File: a.py\n*** Move to: b.py\n*** End Patch"
        )

        self.assertEqual(operations[0].move_path, "b.py")
        self.assertEqual(operations[0].diff, "")

    def test_rejects_move_to_outside_an_update_header(self):
        with self.assertRaisesRegex(ValueError, "only valid under Update File"):
            parse_patch_envelope(
                "*** Begin Patch\n*** Add File: a.py\n*** Move to: b.py\n+x\n*** End Patch"
            )
        with self.assertRaisesRegex(ValueError, "right after its Update File header"):
            parse_patch_envelope(
                "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n*** Move to: b.py\n*** End Patch"
            )

    def test_rejects_a_move_destination_used_twice(self):
        with self.assertRaisesRegex(ValueError, "Duplicate file operation for 'b.py'"):
            parse_patch_envelope(
                "*** Begin Patch\n*** Update File: a.py\n*** Move to: b.py\n@@\n-x\n+y\n"
                "*** Update File: b.py\n@@\n-x\n+z\n*** End Patch"
            )

    def test_ignores_preamble_outside_envelope(self):
        operations = parse_patch_envelope(
            "prefix\n*** Begin Patch\n*** Delete File: a.py\n*** End Patch"
        )
        self.assertEqual([(op.action, op.path) for op in operations], [("delete", "a.py")])

    def test_wraps_update_file_body_missing_envelope(self):
        operations = parse_patch_envelope("*** Update File: app.py\n@@\n-OLD = 1\n+NEW = 1")
        self.assertEqual([(op.action, op.path) for op in operations], [("update", "app.py")])
        self.assertIn("-OLD = 1", operations[0].diff)

    def test_accepts_markdown_fence(self):
        operations = parse_patch_envelope(
            "```patch\n*** Update File: app.py\n@@\n-a\n+b\n```"
        )
        self.assertEqual([(op.action, op.path) for op in operations], [("update", "app.py")])
        self.assertIn("-a", operations[0].diff)

    def test_accepts_heredoc_and_json_wrapper(self):
        body = "*** Begin Patch\n*** Add File: hello.txt\n+hi\n*** End Patch"
        heredoc = parse_patch_envelope(f"<<'EOF'\n{body}\nEOF\n")
        self.assertEqual([(op.action, op.path) for op in heredoc], [("add", "hello.txt")])
        wrapped = parse_patch_envelope('{"patch": "*** Update File: app.py\\n@@\\n-a\\n+b"}')
        self.assertEqual([(op.action, op.path) for op in wrapped], [("update", "app.py")])
        command = parse_patch_envelope(
            '{"command": ["apply_patch", "*** Delete File: obsolete.py"]}'
        )
        self.assertEqual([(op.action, op.path) for op in command], [("delete", "obsolete.py")])

    def test_accepts_begin_without_end_and_trailing_marker_space(self):
        operations = parse_patch_envelope(
            "*** Begin Patch  \n*** Update File: app.py\n@@\n-a\n+b"
        )
        self.assertEqual([(op.action, op.path) for op in operations], [("update", "app.py")])

    def test_rejects_text_with_no_file_header(self):
        with self.assertRaisesRegex(ValueError, "Update/Add/Delete File"):
            parse_patch_envelope("just some text")
        with self.assertRaisesRegex(ValueError, "Update/Add/Delete File"):
            parse_patch_envelope("```\n@@\n-a\n+b\n```")

    def test_merges_duplicate_update_file_sections_for_same_path(self):
        patch = (
            "*** Begin Patch\n"
            "*** Update File: app.py\n"
            "@@\n"
            "-a = 1\n"
            "+a = 2\n"
            "*** Update File: app.py\n"
            "@@\n"
            "-b = 1\n"
            "+b = 2\n"
            "*** End Patch"
        )
        operations = parse_patch_envelope(patch)
        self.assertEqual(len(operations), 1)
        self.assertEqual((operations[0].action, operations[0].path), ("update", "app.py"))
        result = apply_diff("a = 1\nmid = 0\nb = 1\n", operations[0].diff, mode="default")
        self.assertEqual(result, "a = 2\nmid = 0\nb = 2\n")

    def test_create_mode_ignores_leading_hunk_header(self):
        self.assertEqual(apply_diff("", "@@\n+line1\n+line2", mode="create"), "line1\nline2\n")
        self.assertEqual(
            apply_diff("", "@@ -0,0 +1,2 @@\n+line1\n+line2", mode="create"),
            "line1\nline2\n",
        )
        with self.assertRaisesRegex(ValueError, "Invalid Add File Line"):
            apply_diff("", "@@ not a hunk header\n+line1", mode="create")

    def test_indented_begin_patch_in_hunk_is_not_nested_marker(self):
        patch = (
            "*** Begin Patch\n"
            "*** Update File: doc.py\n"
            "@@\n"
            "     \"\"\"Example:\n"
            "     *** Begin Patch\n"
            "-    old\n"
            "+    new\n"
            "*** End Patch"
        )
        operations = parse_patch_envelope(patch)
        self.assertEqual(len(operations), 1)
        original = '    """Example:\n    *** Begin Patch\n    old\n'
        self.assertEqual(
            apply_diff(original, operations[0].diff, mode="default"),
            '    """Example:\n    *** Begin Patch\n    new\n',
        )


if __name__ == '__main__':
    unittest.main()
