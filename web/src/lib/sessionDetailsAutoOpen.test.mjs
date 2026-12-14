import assert from "node:assert/strict";
import test from "node:test";
import {
  gitChangesSignature,
  hasGitCodeChanges,
  shouldAutoOpenSessionDetails,
} from "./sessionDetailsAutoOpen.ts";

test("hasGitCodeChanges detects uncommitted changes from changes or changed", () => {
  assert.equal(hasGitCodeChanges(null), false);
  assert.equal(hasGitCodeChanges({ changed: [], changes: [] }), false);
  assert.equal(
    hasGitCodeChanges({ changed: ["web/src/App.tsx"], changes: [{ path: "web/src/App.tsx", status: "M", added: 3, removed: 1 }] }),
    true,
  );
  assert.equal(hasGitCodeChanges({ changed: ["README.md"] }), true);
});

test("shouldAutoOpenSessionDetails opens once per change signature and stays closed after dismiss", () => {
  const dirty = {
    changed: ["a.ts"],
    changes: [{ path: "a.ts", status: "M", added: 5, removed: 2 }],
  };
  const first = shouldAutoOpenSessionDetails({
    status: dirty,
    handledSignature: null,
    detailsOpen: false,
  });
  assert.equal(first.open, true);
  assert.ok(first.nextHandledSignature.length > 0);

  // User dismissed popover; same git status must not reopen it.
  const afterDismiss = shouldAutoOpenSessionDetails({
    status: dirty,
    handledSignature: first.nextHandledSignature,
    detailsOpen: false,
  });
  assert.equal(afterDismiss.open, false);

  // Subsequent edits produce a new signature and auto-open again.
  const dirtier = {
    changed: ["a.ts", "b.ts"],
    changes: [
      { path: "a.ts", status: "M", added: 5, removed: 2 },
      { path: "b.ts", status: "?", added: 10, removed: 0 },
    ],
  };
  const next = shouldAutoOpenSessionDetails({
    status: dirtier,
    handledSignature: afterDismiss.nextHandledSignature,
    detailsOpen: false,
  });
  assert.equal(next.open, true);
  assert.notEqual(next.nextHandledSignature, afterDismiss.nextHandledSignature);
});

test("shouldAutoOpenSessionDetails resets signature when repo becomes clean", () => {
  const dirty = {
    changed: ["a.ts"],
    changes: [{ path: "a.ts", status: "M", added: 1, removed: 0 }],
  };
  const clean = { changed: [], changes: [] };
  const sig = gitChangesSignature(dirty);

  const afterClean = shouldAutoOpenSessionDetails({
    status: clean,
    handledSignature: sig,
    detailsOpen: false,
  });
  assert.equal(afterClean.open, false);
  assert.equal(afterClean.nextHandledSignature, "");

  // New changes after commit/clean state should auto-open again.
  const dirtyAgain = shouldAutoOpenSessionDetails({
    status: dirty,
    handledSignature: afterClean.nextHandledSignature,
    detailsOpen: false,
  });
  assert.equal(dirtyAgain.open, true);
});

test("shouldAutoOpenSessionDetails does not request open when already open but records signature", () => {
  const dirty = {
    changed: ["a.ts"],
    changes: [{ path: "a.ts", status: "M", added: 2, removed: 1 }],
  };
  const res = shouldAutoOpenSessionDetails({
    status: dirty,
    handledSignature: null,
    detailsOpen: true,
  });
  assert.equal(res.open, false);
  assert.equal(res.nextHandledSignature, gitChangesSignature(dirty));
});
