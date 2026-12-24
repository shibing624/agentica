# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Custom LLM endpoint demo - Demonstrates using OpenAIChat for custom endpoints

This example shows how to use custom LLM endpoints that are compatible with OpenAI API.
"""
import sys
import os
import asyncio

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Message
from agentica.agent.printer import print_stream
from agentica.model.openai.chat import OpenAIChat


async def main():
    # Example 1: Custom endpoint with OpenAIChat
    print("=" * 60)
    print("Example 1: Custom Endpoint with OpenAIChat")
    print("=" * 60)

    model = OpenAIChat(
        id='your-model-id',
        api_key='your_api_key',
        base_url='your_base_url'
    )
    
    print(f"Model: {model}")
    
    # Example 2: Agent with custom endpoint
    print("\n" + "=" * 60)
    print("Example 2: Agent with Custom Endpoint")
    print("=" * 60)
    
    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini"),
        debug=True,
    )
    
    await print_stream(agent.run_stream("你是谁？详细介绍自己"))
    
    # Example 3: Local model (e.g., Ollama)
    print("\n" + "=" * 60)
    print("Example 3: Local Model (Ollama)")
    print("=" * 60)
    
    print("""
To use a local Ollama model:

    from agentica import Agent, create_model
    from agentica.agent.printer import print_result
    
    model = create_model("ollama:llama3.2", host="http://localhost:11434")
    
    agent = Agent(model=model)
    print_result(await agent.run("Hello!"))
    """)


if __name__ == "__main__":
    asyncio.run(main())
