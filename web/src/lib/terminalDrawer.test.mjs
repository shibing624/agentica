import assert from "node:assert/strict";
import test from "node:test";
import {
  addDrawerTerminal,
  closeDrawerTerminal,
  createEmptyDrawerState,
  resolveDrawerLayout,
  selectDrawerTerminal,
} from "./terminalDrawer.ts";

test("splitting and closing keep session preferences and only the last close collapses the drawer", () => {
  const empty = createEmptyDrawerState();
  assert.equal(empty.open, false);
  const first = addDrawerTerminal({ ...empty, open: true, height: 315 }, "a");
  const split = addDrawerTerminal(first, "b", "vertical");
  assert.equal(split.open, true);
  assert.equal(split.height, 315);
  assert.deepEqual(closeDrawerTerminal(split, "b"), { ...first, groups: [{ ...first.groups[0], direction: "vertical" }] });
  assert.deepEqual(closeDrawerTerminal(first, "a"), { ...empty, height: 315 });
  assert.equal(addDrawerTerminal({ ...first, open: false }, "late").open, false);
});

test("new terminal creates separate group and switching selects its group cleanly", () => {
  let s = createEmptyDrawerState();
  s = addDrawerTerminal(s, "t1", "new");
  assert.equal(s.activeId, "t1");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t1"]);
  assert.equal(resolveDrawerLayout(s).hasSidebar, false);

  s = addDrawerTerminal(s, "t2", "new");
  assert.equal(s.activeId, "t2");
  assert.equal(s.groups.length, 2);
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t2"]);
  assert.equal(resolveDrawerLayout(s).hasSidebar, true);

  s = selectDrawerTerminal(s, "t1");
  assert.equal(s.activeId, "t1");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t1"]);
});

test("horizontal and vertical splits share one group while keeping separate new terminals distinct", () => {
  let s = createEmptyDrawerState();
  s = addDrawerTerminal(s, "t1", "new");
  s = addDrawerTerminal(s, "t2", "horizontal");
  assert.equal(s.groups.length, 1);
  assert.equal(resolveDrawerLayout(s).splitDir, "horizontal");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t1", "t2"]);

  // Spawn a standalone terminal t3 in a second group, then switch back and split t1 vertically.
  s = addDrawerTerminal(s, "t3", "new");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t3"]);

  s = selectDrawerTerminal(s, "t1");
  s = addDrawerTerminal(s, "t4", "vertical");
  assert.equal(resolveDrawerLayout(s).splitDir, "vertical");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t1", "t2", "t4"]);
});

test("closing a split terminal selects its sibling in the same group first", () => {
  let s = createEmptyDrawerState();
  s = addDrawerTerminal(s, "t1", "new");
  s = addDrawerTerminal(s, "t2", "horizontal");
  s = addDrawerTerminal(s, "t3", "new");
  s = selectDrawerTerminal(s, "t2");

  s = closeDrawerTerminal(s, "t2");
  assert.equal(s.activeId, "t1");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t1"]);

  s = closeDrawerTerminal(s, "t1");
  assert.equal(s.activeId, "t3");
  assert.deepEqual(resolveDrawerLayout(s).visibleIds, ["t3"]);
  assert.equal(resolveDrawerLayout(s).hasSidebar, false);
});
