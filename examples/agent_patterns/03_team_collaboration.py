# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Multi-agent collaboration demo via Agent.as_tool().

Composes specialised worker agents as tools on a single orchestrator agent.
``Agent.as_tool()`` is the lightweight composition primitive at the Agent
level — for isolated sub-tasks use the ``BuiltinTaskTool`` /
``SubagentRegistry`` runtime.

1. Researcher agent - Searches and analyzes articles
2. Writer agent - Writes articles based on research
3. Coordinator agent - Calls them as tools in the right order
"""
import sys
import os
from textwrap import dedent
from typing import Optional
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
from pathlib import Path

from agentica import Agent, stream
from agentica.agent.config import PromptConfig
from agentica.run.events import RunFinishedEvent, TextDeltaEvent
from agentica.tools.baidu_search_tool import BaiduSearchTool


class NewsArticle(BaseModel):
    title: str = Field(..., description="Title of the article.")
    url: str = Field(..., description="Link to the article.")
    summary: Optional[str] = Field(..., description="Summary of the article if available.")


# Create researcher agent
researcher = Agent(
    model="openai:gpt-4o",
    name="Article Researcher",
    tools=[BaiduSearchTool()],
    description="Given a topic, search for 10 articles and return the 5 most relevant articles.",
    response_model=NewsArticle,
)

# Create writer agent
writer = Agent(
    model="openai:gpt-4o",
    name="Article Writer",
    description="You are a Senior NYT Editor and your task is to write a NYT cover story worthy article.",
    instructions=[
        "You will be provided with news articles and their links.",
        "Carefully read each article and think about the contents",
        "Then generate a final New York Times worthy article in the <article_format> provided below.",
        "Break the article into sections and provide key takeaways at the end.",
        "Make sure the title is catchy and engaging.",
        "Give the section relevant titles and provide details/facts/processes in each section.",
        "Ignore articles that you cannot read or understand.",
        "REMEMBER: you are writing for the New York Times, so the quality of the article is important.",
    ],
    prompt_config=PromptConfig(
        expected_output=dedent(
            """\
    An engaging, informative, and well-structured article in the following format:
    <article_format>
    ## Engaging Article Title

    ### Overview
    {give a brief introduction of the article and why the user should read this report}
    {make this section engaging and create a hook for the reader}

    ### Section 1
    {break the article into sections}
    {provide details/facts/processes in this section}

    ... more sections as necessary...

    ### Takeaways
    {provide key takeaways from the article}

    ### References
    - [Title](url)
    - [Title](url)
    </article_format>
    """
        ),
    ),
)

# Create coordinator that calls researcher/writer as tools
coordinator = Agent(
    name="News Article Coordinator",
    model="openai:gpt-4o",
    instructions=[
        "First call the article_researcher tool with the user's topic.",
        "Then call the article_writer tool with the researcher output to produce the final article.",
        "Return the writer's output to the user.",
    ],
    tools=[
        researcher.as_tool(
            tool_name="article_researcher",
            tool_description="Search the web and return the 5 most relevant articles on a topic.",
        ),
        writer.as_tool(
            tool_name="article_writer",
            tool_description="Write a NYT-worthy article from the provided research notes.",
        ),
    ],
    debug=True,
)


async def main():
    print("=" * 60)
    print("Multi-agent collaboration demo (as_tool composition)")
    print("=" * 60)

    chunks = []
    async for ev in stream(
        coordinator,
        """
        Find the 5 most relevant articles on a topic: 人工智能最新发展,
        Read each article and write a NYT worthy news article. 用中文写。
        """,
    ):
        match ev:
            case TextDeltaEvent(delta=text):
                print(text, end="", flush=True)
                chunks.append(text)
            case RunFinishedEvent():
                print()

    out_path = Path("outputs/team_article.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(chunks), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
