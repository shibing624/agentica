# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: LiteLLM Model Provider

LiteLLM provides a unified interface to call 100+ LLM APIs using the OpenAI format.
Supported providers: OpenAI, Anthropic, Azure, Huggingface, Cohere, Together, Replicate,
Ollama, Bedrock, Vertex AI, and many more.

Usage:
    from agentica.model.litellm import LiteLLMChat

    # Use with provider prefix
    model = LiteLLMChat(id="openai/gpt-4o")
    model = LiteLLMChat(id="anthropic/claude-3-opus-20240229")
    model = LiteLLMChat(id="azure/gpt-4")
    model = LiteLLMChat(id="ollama/llama2")
    
    # Or use the litellm/ prefix for auto-detection in Agent
    agent = Agent(model="litellm/openai/gpt-4o")

Reference: https://docs.litellm.ai/docs/providers
"""
from os import getenv
from dataclasses import dataclass, field
from typing import Optional, List, AsyncIterator, Dict, Any, Union

from pydantic import BaseModel

from agentica.model.base import Model, require_first_choice
from agentica.model.message import Message, strip_volatile_marker
from agentica.model.metrics import Metrics, StreamData
from agentica.model.response import ModelResponse
from agentica.tools.base import FunctionCall, get_function_call_for_tool_call
from agentica.utils.log import logger
from agentica.utils.timer import Timer


@dataclass
class LiteLLMChat(Model):
    """
    LiteLLM Model Provider - Unified interface to 100+ LLM APIs.

    LiteLLM allows you to call OpenAI, Anthropic, Azure, Huggingface, Ollama,
    Replicate, Together, and many more providers using a single interface.

    Attributes:
        id (str): Model identifier with provider prefix (e.g., "openai/gpt-4o", "anthropic/claude-3-opus-20240229")
        name (str): Display name for this model instance
        provider (str): Provider name (auto-detected from id)
        api_key (str): API key for the provider (auto-detected from environment)
        base_url (str): Custom API base URL (optional)

    Example:
        ```python
        from agentica.model.litellm import LiteLLMChat
        from agentica import Agent

        # Direct usage
        model = LiteLLMChat(id="openai/gpt-4o")

        # With Agent
        agent = Agent(
            model=LiteLLMChat(id="anthropic/claude-3-opus-20240229"),
            instructions="You are a helpful assistant."
        )
        ```
    
    Supported Providers:
        - openai/: OpenAI models (gpt-4o, gpt-4, gpt-3.5-turbo, etc.)
        - anthropic/: Anthropic Claude models
        - azure/: Azure OpenAI models
        - ollama/: Local Ollama models
        - huggingface/: Huggingface models
        - together_ai/: Together AI models
        - bedrock/: AWS Bedrock models
        - vertex_ai/: Google Vertex AI models
        - cohere/: Cohere models
        - replicate/: Replicate models
        - zai/: ZhipuAI models
        - and many more...
        
    Reference: https://docs.litellm.ai/docs/providers
    """
    
    id: str = "openai/gpt-4o"
    name: str = "LiteLLM-gpt-4o"
    provider: str = "openai"

    # API configuration
    api_key: Optional[str] = None
    base_url: Optional[str] = None

    api_version: Optional[str] = None  # For Azure
    # Request parameters
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    
    # LiteLLM specific parameters
    timeout: Optional[float] = None
    num_retries: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None
    
    # Thinking/Reasoning parameters for DeepSeek, Claude, etc.
    thinking: Optional[Dict[str, Any]] = None
    reasoning_effort: Optional[str] = None
    
    # Additional request parameters (top-level, merged into the LiteLLM call kwargs)
    request_params: Optional[Dict[str, Any]] = None
    # Vendor-specific passthrough body params (e.g. vLLM top_k_per_token,
    # Together repetition_penalty). Explicit dataclass fields always win.
    extra_body: Optional[Dict[str, Any]] = None
    
    # Internal state
    use_structured_outputs: bool = False
    supports_structured_outputs: bool = True
    
    def __post_init__(self):
        """Validate LiteLLM is installed and initialize base."""
        super().__post_init__()
        try:
            from litellm import completion, acompletion
        except ImportError:
            raise ImportError(
                "LiteLLM is not installed. Please install it with: pip install litellm"
            )
    
    def _get_api_key(self) -> Optional[str]:
        """Get API key from instance or environment based on provider."""
        if self.api_key:
            return self.api_key
            
        provider = self.id.split("/")[0].lower() if "/" in self.id else ""
        
        env_key_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "azure": "AZURE_API_KEY",
            "cohere": "COHERE_API_KEY",
            "huggingface": "HUGGINGFACE_API_KEY",
            "together_ai": "TOGETHER_API_KEY",
            "together": "TOGETHER_API_KEY",
            "replicate": "REPLICATE_API_KEY",
            "bedrock": "AWS_ACCESS_KEY_ID",
            "vertex_ai": "GOOGLE_APPLICATION_CREDENTIALS",
            "groq": "GROQ_API_KEY",
            "mistral": "MISTRAL_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "zai": "ZAI_API_KEY",
            "zhipuai": "ZHIPUAI_API_KEY",
        }
        
        env_var = env_key_map.get(provider)
        if env_var:
            return getenv(env_var)
        return None
    
    def set_output_cap(self, max_output_tokens: int) -> None:
        self.max_tokens = max_output_tokens

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        """Build request parameters for LiteLLM."""
        params: Dict[str, Any] = {}
        
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.frequency_penalty is not None:
            params["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        if self.stop is not None:
            params["stop"] = self.stop
        if self.seed is not None:
            params["seed"] = self.seed
        if self.timeout is not None:
            params["timeout"] = self.timeout
        if self.num_retries is not None:
            params["num_retries"] = self.num_retries
        if self.metadata is not None:
            params["metadata"] = self.metadata
        if self.base_url is not None:
            params["api_base"] = self.base_url
        if self.api_version is not None:
            params["api_version"] = self.api_version
        
        # Thinking/Reasoning parameters
        if self.thinking is not None:
            params["thinking"] = self.thinking
        if self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort

        # Structured output via response_format (json_schema)
        if (
            self.response_format is not None
            and self.use_structured_outputs
            and isinstance(self.response_format, type)
            and issubclass(self.response_format, BaseModel)
        ):
            schema = self.response_format.model_json_schema()
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": self.response_format.__name__,
                    "schema": schema,
                },
            }
        elif self.response_format is not None:
            params["response_format"] = self.response_format

        # Add tools if present
        if self.tools is not None:
            tools_for_api = self.get_tools_for_api()
            if tools_for_api:
                params["tools"] = tools_for_api
                params["tool_choice"] = self.get_tool_choice() or "auto"
            
        # Merge vendor-specific extra_body. Explicit fields already in params
        # take precedence — extra_body cannot override them.
        if self.extra_body:
            for key, value in self.extra_body.items():
                if key not in params:
                    params[key] = value

        # Merge additional request params
        if self.request_params:
            params.update(self.request_params)

        return params
    
    def get_tools_for_api(self) -> Optional[List[Dict[str, Any]]]:
        """Convert tools to API format."""
        if self.tools is None:
            return None
        return [tool if isinstance(tool, dict) else tool.model_dump() for tool in self.tools]
    
    def format_message(self, message: Message) -> Dict[str, Any]:
        """Format a message for LiteLLM API."""
        if message.role == "user" and message.images:
            message = self.add_images_to_message(message=message, images=message.images)

        msg_dict: Dict[str, Any] = {"role": message.role}
        
        if message.content is not None:
            msg_dict["content"] = strip_volatile_marker(message.role, message.content)
        if message.name is not None:
            msg_dict["name"] = message.name
        if message.tool_call_id is not None:
            msg_dict["tool_call_id"] = message.tool_call_id
        if message.tool_calls is not None:
            msg_dict["tool_calls"] = message.tool_calls
            
        return msg_dict
    
    async def invoke(self, messages: List[Message]) -> Any:
        """Send an async completion request to LiteLLM."""
        from litellm import acompletion
        api_key = self._get_api_key()
        
        response = await acompletion(
            model=self.id,
            messages=[self.format_message(m) for m in messages],
            api_key=api_key,
            **self.request_kwargs,
        )
        return response
    
    async def invoke_stream(self, messages: List[Message]) -> Any:
        """Send an async streaming completion request to LiteLLM.

        Wrapped in ``stream_with_retry`` so transient gateway / SSE-parser
        errors that happen before any chunk is yielded retry automatically.
        """
        from litellm import acompletion
        from agentica.model.stream_retry import stream_with_retry

        api_key = self._get_api_key()
        formatted = [self.format_message(m) for m in messages]

        async def _open():
            return await acompletion(
                model=self.id,
                messages=formatted,
                api_key=api_key,
                stream=True,
                **self.request_kwargs,
            )

        async for chunk in stream_with_retry(
            _open,
            extra_substrings=self.extra_retryable_substrings,
            provider_label=f"litellm/{self.id}",
        ):
            yield chunk

    # handle_tool_calls, handle_stream_tool_calls, update_usage_metrics,
    # update_stream_metrics are all inherited from Model base class.

    def _create_assistant_message(
            self,
            response_message: Any,
            metrics: Metrics,
            response_usage: Any,
    ) -> Message:
        """Create assistant message from response."""
        content = getattr(response_message, 'content', None) or ""
        if isinstance(content, str):
            content = content.lstrip("\n")
        reasoning_content = getattr(response_message, 'reasoning_content', None)
        
        assistant_message = Message(
            role="assistant",
            content=content,
            reasoning_content=reasoning_content,
        )
        
        # Handle tool calls
        tool_calls = getattr(response_message, 'tool_calls', None)
        if tool_calls:
            assistant_message.tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in tool_calls
            ]
        
        self.update_usage_metrics(assistant_message, metrics, response_usage)
        return assistant_message

    def _merge_tool_call_deltas(self, deltas: List[Any]) -> List[Dict[str, Any]]:
        """Merge streaming tool call deltas into complete tool calls."""
        tool_calls: List[Dict[str, Any]] = []
        id_to_pos: Dict[str, int] = {}
        index_active_pos: Dict[int, int] = {}

        def _new_entry(tid, fname, fargs) -> Dict[str, Any]:
            return {
                "id": tid or "",
                "type": "function",
                "function": {"name": fname or "", "arguments": fargs or ""},
            }

        def _merge_into(entry: Dict[str, Any], tid, fname, fargs) -> None:
            if tid:
                entry["id"] = tid
            if fname:
                entry["function"]["name"] += fname
            if fargs:
                entry["function"]["arguments"] += fargs

        for delta in deltas:
            idx = getattr(delta, "index", None)
            tid = getattr(delta, "id", None)
            fn = getattr(delta, "function", None)
            fname = fn.name if fn else None
            fargs = fn.arguments if fn else None

            if isinstance(idx, int) and not isinstance(idx, bool):
                if tid and tid in id_to_pos:
                    pos = id_to_pos[tid]
                    _merge_into(tool_calls[pos], tid, fname, fargs)
                    index_active_pos[idx] = pos
                    continue

                pos = index_active_pos.get(idx)
                if pos is None:
                    if idx < len(tool_calls) and tool_calls[idx]:
                        pos = len(tool_calls)
                        tool_calls.append({})
                    else:
                        if len(tool_calls) <= idx:
                            tool_calls.extend([{}] * (idx - len(tool_calls) + 1))
                        pos = idx
                entry = tool_calls[pos]
                if not entry:
                    tool_calls[pos] = _new_entry(tid, fname, fargs)
                elif tid and entry["id"] and entry["id"] != tid:
                    pos = len(tool_calls)
                    tool_calls.append(_new_entry(tid, fname, fargs))
                else:
                    _merge_into(entry, tid, fname, fargs)
                index_active_pos[idx] = pos
                if tid:
                    id_to_pos[tid] = pos
                continue

            if tid and tid in id_to_pos:
                _merge_into(tool_calls[id_to_pos[tid]], tid, fname, fargs)
            elif tid:
                tool_calls.append(_new_entry(tid, fname, fargs))
                id_to_pos[tid] = len(tool_calls) - 1
            elif tool_calls:
                _merge_into(tool_calls[-1], tid, fname, fargs)
            else:
                tool_calls.append(_new_entry(tid, fname, fargs))

        return [tc for tc in tool_calls if tc]
    
    async def response(self, messages: List[Message]) -> ModelResponse:
        """Generate a response from the model (async-only)."""
        self.sanitize_messages(messages)
        self._log_messages(messages)
        model_response = ModelResponse()
        metrics = Metrics()
        
        metrics.response_timer.start()
        response = await self.invoke(messages)
        metrics.response_timer.stop()
        
        first_choice = require_first_choice(response, context=f"LiteLLMChat '{self.id}'")
        response_message = first_choice.message
        response_usage = getattr(response, 'usage', None)
        
        assistant_message = self._create_assistant_message(
            response_message=response_message,
            metrics=metrics,
            response_usage=response_usage
        )
        
        messages.append(assistant_message)
        assistant_message.log()
        metrics.log()
        
        if assistant_message.content is not None:
            model_response.content = assistant_message.get_content_string()
        if assistant_message.reasoning_content is not None:
            model_response.reasoning_content = assistant_message.reasoning_content

        # Parse structured output
        if (
            self.response_format is not None
            and self.use_structured_outputs
            and isinstance(self.response_format, type)
            and issubclass(self.response_format, BaseModel)
            and assistant_message.content
        ):
            try:
                content_str = assistant_message.get_content_string()
                parsed_object = self.response_format.model_validate_json(content_str)
                model_response.parsed = parsed_object
            except Exception as e:
                logger.warning(f"Error parsing structured output from LiteLLM: {e}")

        # Expose finish_reason so Runner's agentic loop can detect truncation
        finish_reason = first_choice.finish_reason
        model_response.finish_reason = finish_reason
        self.last_finish_reason = finish_reason

        tool_role = "tool"
        if await self.handle_tool_calls(
                assistant_message=assistant_message,
                messages=messages,
                model_response=model_response,
                tool_role=tool_role,
        ) is not None:
            return model_response

        return model_response
    
    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        """Generate a streaming response from the model (async-only)."""
        self.sanitize_messages(messages)
        self._log_messages(messages)
        
        stream_data = StreamData()
        metrics = Metrics()
        stream_finish_reason = None

        metrics.response_timer.start()
        async for chunk in self.invoke_stream(messages):
            if chunk.choices and len(chunk.choices) > 0:
                if metrics.completion_tokens == 0:
                    metrics.time_to_first_token = metrics.response_timer.elapsed
                metrics.completion_tokens += 1

                # Capture finish_reason from the final chunk
                if chunk.choices[0].finish_reason is not None:
                    stream_finish_reason = chunk.choices[0].finish_reason

                delta = chunk.choices[0].delta
                
                # Handle reasoning content
                if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                    stream_data.response_reasoning_content += delta.reasoning_content
                    yield ModelResponse(reasoning_content=delta.reasoning_content)
                
                # Handle content
                if hasattr(delta, "content") and delta.content:
                    stream_data.response_content += delta.content
                    yield ModelResponse(content=delta.content)
                
                # Handle tool calls
                if hasattr(delta, "tool_calls") and delta.tool_calls:
                    if stream_data.response_tool_calls is None:
                        stream_data.response_tool_calls = []
                    stream_data.response_tool_calls.extend(delta.tool_calls)
            
            # Handle usage in streaming
            if hasattr(chunk, "usage") and chunk.usage:
                metrics.input_tokens = getattr(chunk.usage, 'prompt_tokens', 0)
                metrics.output_tokens = getattr(chunk.usage, 'completion_tokens', 0)
                metrics.total_tokens = getattr(chunk.usage, 'total_tokens', 0)
        
        metrics.response_timer.stop()
        
        # Create assistant message
        assistant_message = Message(role="assistant")
        if stream_data.response_content:
            assistant_message.content = stream_data.response_content.lstrip("\n")
        if stream_data.response_reasoning_content:
            assistant_message.reasoning_content = stream_data.response_reasoning_content
        if stream_data.response_tool_calls:
            assistant_message.tool_calls = self._merge_tool_call_deltas(stream_data.response_tool_calls)
        
        self.update_stream_metrics(assistant_message=assistant_message, metrics=metrics)

        # Expose finish_reason so Runner's agentic loop can detect truncated output
        self.last_finish_reason = stream_finish_reason

        messages.append(assistant_message)
        assistant_message.log()
        metrics.log()
        
        # Handle tool calls
        if assistant_message.tool_calls and len(assistant_message.tool_calls) > 0 and self.run_tools:
            tool_role = "tool"
            async for tool_call_response in self.handle_stream_tool_calls(
                assistant_message=assistant_message,
                messages=messages,
                tool_role=tool_role
            ):
                yield tool_call_response
