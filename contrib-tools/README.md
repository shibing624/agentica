# agentica-contrib-tools

Optional third-party and community integration tools split out of the core
[`agentica`](https://github.com/shibing624/agentica) package as part of the
Agentica SDK v2 refactor.

Core `agentica` ships lean with built-in agent toolsets and essential web/MCP/CLI
integrations. Install `agentica-contrib-tools` when you want ready-made wrappers
for academic databases, finance, media generation, SQL, cloud sandboxes, or
other third-party APIs.

> **Versioning**: `agentica-contrib-tools` is versioned in lockstep with
> `agentica` via `scripts/versions.py` (released from the same tag) and is
> compatible with `agentica>=1.7.0`.

## Installation

```bash
pip install agentica-contrib-tools                   # base package (lazy imports)
pip install "agentica-contrib-tools[research]"       # Arxiv, Wikipedia, Newspaper, DBLP
pip install "agentica-contrib-tools[finance]"        # YFinance
pip install "agentica-contrib-tools[crawl]"          # Apify, Newspaper, Jina
pip install "agentica-contrib-tools[media]"          # CogView, CogVideo, VideoDownload/Analysis
pip install "agentica-contrib-tools[sandbox]"        # E2B, Jupyter notebook runner
pip install "agentica-contrib-tools[sql]"            # SQLAlchemy SQL tool
pip install "agentica-contrib-tools[search]"         # Wikipedia
pip install "agentica-contrib-tools[comms]"          # Resend email
pip install "agentica-contrib-tools[memory]"         # Memori
pip install "agentica-contrib-tools[all]"            # all optional tool dependencies
```

## Usage

All tool classes are exported lazily from `agentica_contrib_tools`, so importing
the package does not eagerly pull optional third-party SDKs:

```python
import asyncio
from agentica import Agent, run, create_model
from agentica_contrib_tools import ArxivTool, WeatherTool, WikipediaTool

async def main():
    agent = Agent(
        model="openai:gpt-4o-mini",  # or create_model("openai:gpt-4o-mini", temperature=0.2)
        tools=[ArxivTool(), WeatherTool(), WikipediaTool()],
    )
    res = await run(agent, "Search recent papers on prompt caching on arXiv")
    print(res.content)

asyncio.run(main())
```

Or import directly from the individual tool module:

```python
from agentica_contrib_tools.arxiv_tool import ArxivTool
from agentica_contrib_tools.e2b_tool import E2BExecuteTool
from agentica_contrib_tools.sql_tool import SQLTool
```

## Included Tools

| Category | Module | Exported Classes |
|---|---|---|
| Research / Search | `arxiv_tool` | `ArxivTool` |
| Research / Search | `dblp_tool` | `DblpTool` |
| Research / Search | `hackernews_tool` | `HackerNewsTool` |
| Research / Search | `wikipedia_tool` | `WikipediaTool` |
| Web / Crawl | `apify_tool` | `ApifyTool` |
| Web / Crawl | `jina_tool` | `JinaTool` |
| Web / Crawl | `newspaper_tool` | `NewspaperTool` |
| Finance / Data | `yfinance_tool` | `YFinanceTool` |
| Finance / Data | `weather_tool` | `WeatherTool` |
| Finance / Data | `sql_tool` | `SQLTool` |
| Code / Sandbox | `code_tool` | `CodeTool` |
| Code / Sandbox | `e2b_tool` | `E2BExecuteTool` |
| Code / Sandbox | `run_nb_code_tool` | `RunNbCodeTool`, `RunNbCodeWrapper` |
| Media / Generation | `cogvideo_tool` | `CogVideoTool` |
| Media / Generation | `cogview_tool` | `CogViewTool` |
| Media / Generation | `dalle_tool` | `DalleTool` |
| Media / Generation | `video_analysis_tool` | `VideoAnalysisTool` |
| Media / Generation | `video_download_tool` | `VideoDownloaderTool`, `capture_screenshot` |
| Media / Generation | `volc_tts_tool` | `VolcTtsTool` |
| Integrations | `airflow_tool` | `AirflowTool` |
| Integrations | `memori_tool` | `MemoriTool` |
| Integrations | `resend_tools` | `ResendTools` |

> `AirflowTool.save_dag_file` / `read_dag_file` only accept a `dag_file` path
> relative to and inside `dags_dir`. Absolute paths and paths that escape
> `dags_dir` raise `ValueError`.
