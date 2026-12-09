import assert from "node:assert/strict";
import test from "node:test";
import { formatModelSwitchEndpoint, projectMonogram, projectToneColor } from "./projectBadge.ts";

test("projectMonogram derives 1-2 uppercase initials from workspace names", () => {
  assert.equal(projectMonogram("agentica"), "AG");
  assert.equal(projectMonogram("deepseek-harness"), "DH");
  assert.equal(projectMonogram("my_app"), "MA");
  assert.equal(projectMonogram("t3code"), "T3");
  assert.equal(projectMonogram(""), "AG");
});

test("projectToneColor is deterministic per project name", () => {
  assert.equal(projectToneColor("agentica"), projectToneColor("Agentica"));
  assert.match(projectToneColor("agentica"), /^#[0-9a-f]{6}$/);
});

test("formatModelSwitchEndpoint formats provider badges and readable labels", () => {
  assert.deepEqual(
    formatModelSwitchEndpoint({ provider: "deepseek", model: "deepseek-v4-flash", profile: "deepseek-v4-flash" }),
    { code: "DS", color: "#3b82f6", label: "deepseek-v4-flash" },
  );
  assert.deepEqual(
    formatModelSwitchEndpoint({ provider: "openai", model: "hy4", profile: "hy4" }),
    { code: "OA", color: "#10a37f", label: "hy4 (openai/hy4)" },
  );
  assert.deepEqual(
    formatModelSwitchEndpoint({ provider: "anthropic", model: "claude-sonnet-4-5", profile: "fast", effort: "high" }),
    { code: "AN", color: "#d97757", label: "fast (anthropic/claude-sonnet-4-5) · high" },
  );
});
