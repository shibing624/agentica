import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const sb = await vite.ssrLoadModule("/src/lib/sidebarAutoCollapse.ts");
after(() => vite.close());

test("narrow windows auto-collapse and widening restores the user's preference", () => {
  assert.equal(sb.isNarrowViewport(1023), true);
  assert.equal(sb.isNarrowViewport(1024), false);
  assert.equal(sb.isNarrowViewport(0), false);

  let st = sb.initialSidebarAutoState();
  assert.equal(sb.sidebarCollapsed(st, false), false);
  assert.equal(sb.sidebarCollapsed(st, true), true);

  // Squeeze: collapsed, preference untouched. Widen: back to expanded.
  st = sb.onNarrowChange(st);
  assert.equal(sb.sidebarCollapsed(st, true), true);
  st = sb.onNarrowChange(st);
  assert.equal(sb.sidebarCollapsed(st, false), false);

  // A wide-window collapse survives a squeeze and comes back on widening.
  st = sb.toggleSidebarAuto(st, false);
  assert.equal(st.wideCollapsed, true);
  assert.equal(sb.sidebarCollapsed(st, true), true);
  assert.equal(sb.sidebarCollapsed(st, false), true);
});

test("a narrow toggle is an override that never overwrites the wide preference", () => {
  let st = sb.initialSidebarAutoState();
  st = sb.onNarrowChange(st);

  // Expand while narrow: only the override flips.
  st = sb.toggleSidebarAuto(st, true);
  assert.deepEqual(st, { wideCollapsed: false, narrowExpanded: true });
  assert.equal(sb.sidebarCollapsed(st, true), false);

  // Crossing the breakpoint drops the override; wide state is the preference.
  st = sb.onNarrowChange(st);
  assert.equal(sb.sidebarCollapsed(st, false), false);

  // Explicit drag-collapse at wide width sticks across a squeeze.
  st = sb.collapseSidebarAuto(st, false);
  assert.equal(st.wideCollapsed, true);
  assert.equal(sb.sidebarCollapsed(st, true), true);
  assert.equal(sb.sidebarCollapsed(st, false), true);

  // Drag-collapse while narrow must not touch the wide preference.
  const narrowOnly = sb.collapseSidebarAuto(sb.initialSidebarAutoState(), true);
  assert.deepEqual(narrowOnly, { wideCollapsed: false, narrowExpanded: false });
});
