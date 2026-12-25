# @agentica-ai/sdk

> **This is a Gateway Client, not the Agentica Agent SDK.**
> `@agentica-ai/sdk` is the **HTTP/SSE client for a running
> [`agentica-gateway`](https://github.com/shibing624/agentica) server**. It is
> not the in-process Python Agent Harness SDK: there is no local `Agent`,
> `Middleware`, tool loop, or `stream()` here, and nothing is ported from
> Python. Chat, tools, sessions and memory all live inside the gateway process;
> this package only sends the same REST/SSE calls the Web UI uses.
>
> If you want to *define and run* an agent inside your own process, you want
> the Python SDK (`pip install agentica`, see
> [`docs/SDK_V2_SPEC.md`](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md)
> and [`docs/API.md`](https://github.com/shibing624/agentica/blob/main/docs/API.md)).
> If you are writing a Node/TypeScript program that talks to a gateway someone
> already started, you are in the right place.

TypeScript HTTP client for a running [`agentica-gateway`](https://github.com/shibing624/agentica). It is **not** a port of the Python `Agent` runtime: chat, tools and memory stay in that process. This package sends the same REST/SSE calls the Web UI uses.

Starting the Web UI is unchanged: `uv tool install "agentica[gateway]"` then `agentica-gateway`. You only need this package if you are writing a Node/TypeScript program that talks to that gateway.

## What this package is (and is not)

| | `@agentica-ai/sdk` (this package) | Python `agentica` SDK |
|---|---|---|
| Role | Gateway HTTP/SSE **client** | In-process Agent **Harness** SDK |
| Runs an agent loop | No — the gateway does | Yes — in your Python process |
| Tools / models / memory | Configured on the gateway | Composed in code |
| Surface | `health()`, `sessions.*`, `chat.*` | `Agent`, `run()`, `stream()`, `Middleware`, `Toolset` |
| Language | TypeScript / Node 18+ | Python |

The two are complementary: a Node app uses this client to drive a gateway that is
running the Python SDK underneath. See
[`docs/rfcs/sdk-v2-ai-agent-first-refactor.md`](https://github.com/shibing624/agentica/blob/main/docs/rfcs/sdk-v2-ai-agent-first-refactor.md)
for the v2 positioning (the RFC proposes renaming the package to
`@agentica-ai/client` so the distinction is obvious from the name; the wire API
stays compatible).

## Install

```bash
npm install @agentica-ai/sdk
```

Always the scoped name **`@agentica-ai/sdk`**. The CLI talks to `https://registry.npmjs.org/` (not `www.npmjs.com`). Requires Node 18+ (native `fetch`).

## Usage

```ts
import { Agentica } from "@agentica-ai/sdk";

const agentica = new Agentica({
  baseURL: "http://127.0.0.1:8881",
  // Machine token from ~/.agentica/cache/gateway/runtime.json
  // Omit when GATEWAY_AUTH=false.
  apiKey: process.env.AGENTICA_GATEWAY_TOKEN,
});

await agentica.health();

const sessions = await agentica.sessions.list();

for await (const event of agentica.chat.stream({
  session_id: "demo",
  message: "What files are in this repo?",
})) {
  if (event.event === "content") process.stdout.write(String(event.data));
}
```

`baseURL` falls back to `AGENTICA_URL` then `http://127.0.0.1:8881`. `apiKey` falls back to `AGENTICA_GATEWAY_TOKEN`.

Background runs (refresh-safe, same as the Web UI):

```ts
const run = await agentica.chat.createRun({ session_id: "demo", message: "…" });
for await (const event of agentica.chat.events(run.run_id, run.seq)) {
  // reconnect with the last seq after a drop
}
await agentica.chat.approve("demo", toolCallId, "allow");
```

## Auth

Scripts present the **machine token** (`Authorization: Bearer`), not the browser session cookie. Read it from the running gateway's `runtime.json`, or pin it with `AGENTICA_GATEWAY_TOKEN` on both the gateway and the client.

## Develop

```bash
cd sdk-ts
npm install
npm test
```

## Publish

Manual, same as the PyPI wheel. One package: `@agentica-ai/sdk` (org `agentica-ai`). Bump `version` in `package.json` first; do not republish an existing version.

```bash
cd sdk-ts
npm ci
npm test
npm publish --access public --registry https://registry.npmjs.org/
```
