# -*- coding: utf-8 -*-
"""Tests for the budgeted skills catalog renderer."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from agentica.skills.catalog import (
    MAX_SKILL_DESCRIPTION_CHARS,
    SKILL_CATALOG_CHAR_BUDGET,
    cap_skill_description,
    render_skills_catalog,
)
from agentica.skills.skill import Skill
from agentica.skills.skill_registry import SkillRegistry, reset_skill_registry
from agentica.tools.skill_tool import SkillTool


def _skill(name: str, description: str = "", trigger: str = None) -> Skill:
    skill = Skill(
        name=name,
        description=description or f"Desc for {name}",
        path=Path("/tmp"),
        trigger=trigger,
    )
    skill.content = "BODY MUST NOT APPEAR IN CATALOG"
    return skill


class TestSkillCatalogBudget(unittest.TestCase):
    def test_budget_is_a_fixed_char_count(self):
        """Not a share of the model's context_window: the CLI and the gateway
        resolve that from different places, and the catalog is a cached prefix."""
        self.assertEqual(SKILL_CATALOG_CHAR_BUDGET, 12_000)

    def test_description_cap_front_loads(self):
        long = "TRIGGER " + ("x" * 2000)
        capped = cap_skill_description(long)
        self.assertEqual(len(capped), MAX_SKILL_DESCRIPTION_CHARS)
        self.assertTrue(capped.startswith("TRIGGER "))
        self.assertTrue(capped.endswith("..."))


class TestRenderSkillsCatalog(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(render_skills_catalog([]), "")

    def test_does_not_inline_skill_body_or_path(self):
        prompt = render_skills_catalog([_skill("review")])
        self.assertIn("**review**", prompt)
        self.assertNotIn("BODY MUST NOT APPEAR IN CATALOG", prompt)
        self.assertNotIn("/tmp", prompt)
        self.assertIn("Do not carry skills across turns unless re-mentioned", prompt)
        self.assertIn("get_skill_info", prompt)

    def test_summary_omits_workflow(self):
        prompt = render_skills_catalog([_skill("review")], include_workflow=False)
        self.assertIn("**review**", prompt)
        self.assertNotIn("get_skill_info", prompt)

    def test_drops_tail_descriptions_before_omitting_names(self):
        skills = [_skill(f"s{i:02d}", "d" * 1000) for i in range(20)]
        # 20 x 1k descriptions overflow the fixed budget; 20 name lines do not.
        # Descriptions drop from the tail first.
        prompt = render_skills_catalog(skills, include_workflow=False)
        self.assertIn("**s00**", prompt)
        self.assertIn("- s19", prompt)
        self.assertNotIn("**s19**", prompt)
        self.assertLessEqual(len(prompt), SKILL_CATALOG_CHAR_BUDGET)

    def test_omits_tail_when_names_overflow(self):
        skills = [_skill(f"s{i:03d}-" + ("x" * 400), "d") for i in range(60)]
        prompt = render_skills_catalog(skills, include_workflow=False)
        self.assertIn("s000", prompt)
        self.assertIn("omitted to fit the catalog budget", prompt)
        self.assertNotIn("s059", prompt)
        self.assertLessEqual(len(prompt), SKILL_CATALOG_CHAR_BUDGET)

    def test_registry_summary_uses_catalog(self):
        registry = SkillRegistry()
        registry.register(_skill("A", trigger="/a"))
        summary = registry.get_skills_summary()
        self.assertIn("Available skills", summary)
        self.assertIn("**A**", summary)
        self.assertIn("(`/a`)", summary)
        self.assertNotIn("get_skill_instruction", dir(registry))
        self.assertFalse(hasattr(SkillRegistry, "get_skill_instruction"))
        self.assertFalse(hasattr(SkillRegistry, "generate_skills_prompt"))


class TestSkillToolCatalog(unittest.TestCase):
    def setUp(self):
        reset_skill_registry()

    def tearDown(self):
        reset_skill_registry()

    def test_get_system_prompt_does_not_depend_on_the_model_window(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        skill_dir = Path(tmp) / "wide"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: wide\ndescription: " + ("Z" * 800) + "\n---\n\n# Body\n",
            encoding="utf-8",
        )
        tool = SkillTool(custom_skill_dirs=[str(skill_dir)], auto_load=False)
        narrow, wide = MagicMock(), MagicMock()
        narrow.model.context_window = 15_000
        wide.model.context_window = 1_000_000
        tool._agent = narrow
        prompt = tool.get_system_prompt()
        tool._agent = wide
        self.assertEqual(prompt, tool.get_system_prompt())
        self.assertIn("wide", prompt)
        self.assertIn("Do not carry skills across turns unless re-mentioned", prompt)
        self.assertNotIn("# Body", prompt)


if __name__ == "__main__":
    os.environ.setdefault("OPENAI_API_KEY", "fake_openai_key")
    unittest.main()
