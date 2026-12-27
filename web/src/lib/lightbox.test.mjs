import assert from "node:assert/strict";
import test, { after } from "node:test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("../../..", import.meta.url));
const read = (path) => readFile(new URL(path, `file://${root}`), "utf8");

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { stepSlideIndex } = await vite.ssrLoadModule("/src/lib/lightbox.ts");
after(() => vite.close());

test("stepSlideIndex wraps forward and backward across gallery slides", () => {
  assert.equal(stepSlideIndex(0, 1, 3), 1);
  assert.equal(stepSlideIndex(2, 1, 3), 0);
  assert.equal(stepSlideIndex(0, -1, 3), 2);
  assert.equal(stepSlideIndex(1, -1, 3), 0);
  assert.equal(stepSlideIndex(0, 1, 1), 0);
  assert.equal(stepSlideIndex(0, -1, 0), 0);
});

test("multi-image thumbnail strips wire ImageGalleryProvider into ImageLightbox", async () => {
  const [lightbox, workGroup, chatPage, css] = await Promise.all([
    read("web/src/components/ImageLightbox.tsx"),
    read("web/src/components/WorkGroup.tsx"),
    read("web/src/pages/ChatPage.tsx"),
    read("web/src/style.css"),
  ]);
  assert.match(lightbox, /export function ImageGalleryProvider/);
  assert.match(lightbox, /e\.key === "ArrowLeft" \|\| e\.key === "ArrowRight"/);
  assert.match(lightbox, /img-lightbox-nav prev/);
  assert.match(lightbox, /img-lightbox-nav next/);
  assert.match(lightbox, /img-lightbox-counter/);
  assert.equal((workGroup.match(/<ImageGalleryProvider/g) || []).length, 3);
  assert.match(chatPage, /<ImageGalleryProvider/);
  assert.match(css, /\.img-lightbox-nav\.prev/);
  assert.match(css, /\.img-lightbox-nav\.next/);
  assert.match(css, /\.img-lightbox-counter/);
});
