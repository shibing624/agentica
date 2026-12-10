import assert from "node:assert/strict";
import test from "node:test";
import {
  buildFileBreadcrumbs,
  folderDisplayLabel,
  parentFolderPath,
  sortFolderEntries,
} from "./fileBreadcrumbs.ts";

test("buildFileBreadcrumbs creates interactive project root + folder + file crumbs", () => {
  assert.deepEqual(
    buildFileBreadcrumbs("agentica", "web/src/workspace/FilesPanel.tsx", true),
    [
      { label: "agentica", path: "", kind: "project" },
      { label: "web", path: "web", kind: "directory" },
      { label: "src", path: "web/src", kind: "directory" },
      { label: "workspace", path: "web/src/workspace", kind: "directory" },
      { label: "FilesPanel.tsx", path: "web/src/workspace/FilesPanel.tsx", kind: "file" },
    ],
  );
});

test("buildFileBreadcrumbs omits project root when non-interactive (external path)", () => {
  assert.deepEqual(
    buildFileBreadcrumbs("agentica", "/tmp/demo/out.txt", false),
    [
      { label: "tmp", path: "tmp", kind: "directory" },
      { label: "demo", path: "tmp/demo", kind: "directory" },
      { label: "out.txt", path: "tmp/demo/out.txt", kind: "file" },
    ],
  );
});

test("parentFolderPath and folderDisplayLabel handle root and nested folders", () => {
  assert.equal(parentFolderPath(""), null);
  assert.equal(parentFolderPath("web"), "");
  assert.equal(parentFolderPath("web/src/workspace"), "web/src");
  assert.equal(folderDisplayLabel("", "agentica"), "agentica");
  assert.equal(folderDisplayLabel("web/src", "agentica"), "src");
});

test("sortFolderEntries puts directories before files alphabetically", () => {
  const sorted = sortFolderEntries([
    { name: "z.ts", kind: "file" },
    { name: "lib", kind: "dir" },
    { name: "a.ts", kind: "file" },
    { name: "components", kind: "dir" },
  ]);
  assert.deepEqual(sorted.map((e) => `${e.kind}:${e.name}`), [
    "dir:components",
    "dir:lib",
    "file:a.ts",
    "file:z.ts",
  ]);
});
