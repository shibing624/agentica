# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Agent Web Search Demo using ``WebToolset``.

This example demonstrates Agent's web capabilities:
- Web search for information gathering (``WebToolset(include_search=True, include_fetch=True)``)
- URL fetching for detailed content (``WebToolset(include_search=False, include_fetch=True)``)
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run_sync
from agentica.toolsets import WebToolset


def web_search_demo():
    """Demo: Web search for information."""
    print("=" * 60)
    print("Demo 1: Web Search")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o",
        name="WebSearcher",
        description="An assistant with web search capabilities",
        instructions=[
            "You are a helpful assistant.",
            "Search the web for accurate, up-to-date information.",
            "Always cite your sources.",
        ],
        tools=[WebToolset(include_search=True, include_fetch=True)],
        debug=True,
    )

    response = run_sync(
        agent,
        "Search for the latest news about large language models. "
        "Provide a brief summary with sources.",
    )
    print(f"\nResponse:\n{response.content}")


def url_fetch_demo():
    """Demo: Fetch and analyze web content."""
    print("\n" + "=" * 60)
    print("Demo 2: URL Content Fetching")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o",
        name="ContentFetcher",
        description="An assistant that can fetch and analyze web content",
        tools=[WebToolset(include_search=False, include_fetch=True)],
    )

    response = run_sync(
        agent,
        "Fetch the content from https://en.wikipedia.org/wiki/Artificial_intelligence "
        "and provide a brief summary of the main topics covered.",
    )
    print(f"\nResponse:\n{response.content}")


if __name__ == "__main__":
    web_search_demo()
    # url_fetch_demo()  # Uncomment to run
