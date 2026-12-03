"""Test doubles for the chat model, the only external boundary of the agent."""

import json
import re
from collections.abc import Callable, Iterator, Sequence
from operator import itemgetter
from typing import Any, override

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolCall
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


class RecordingChatModel(GenericFakeChatModel):
    """Fake chat model that replays scripted replies and records what it receives.

    `GenericFakeChatModel` only replays replies. Recording the messages of each
    call lets a test check what the agent actually sends to the model, such as
    the whole history on the second turn.

    A scripted reply can be an `AIMessage` with `tool_calls`: the fake model
    asks for a tool the same way Gemini does.
    """

    received: list[list[BaseMessage]] = Field(default_factory=list)
    """The messages of each call, in call order."""

    failure: BaseException | None = None
    """When set, calls raise it instead of replying: an API error, Ctrl+C."""

    fail_from_call: int = 1
    """The first call, counted from 1, that raises `failure`. The earlier calls
    reply as scripted, so a turn can fail after a tool call."""

    fail_until_call: int | None = None
    """The last call that raises `failure`, None for every call after
    `fail_from_call`. The later calls reply as scripted again."""

    bound_tools: list[str] = Field(default_factory=list)
    """The names of the tools declared with `bind_tools`."""

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received.append(list(messages))
        call = len(self.received)
        last_failing = self.fail_until_call or call
        if self.failure is not None and self.fail_from_call <= call <= last_failing:
            raise self.failure
        return super()._generate(messages, stop, run_manager, **kwargs)

    @override
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        # GenericFakeChatModel streams only text replies: it rejects a list of
        # content blocks, as Gemini 3 sends, and drops tool calls. This streams
        # the text word by word, then the tool calls and the token counts, like
        # Gemini.
        reply = self._generate(messages, stop, run_manager, **kwargs)
        message = reply.generations[0].message
        if isinstance(message.content, str):
            pieces: list[str | list[str | dict[str, Any]]] = [
                piece for piece in re.split(r"(\s)", message.content) if piece
            ]
        else:
            pieces = [message.content]
        calls = message.tool_calls if isinstance(message, AIMessage) else []
        chunks = [AIMessageChunk(content=piece, id=message.id) for piece in pieces]
        if calls or not chunks:
            tool_chunks = [
                tool_call_chunk(
                    name=call["name"],
                    args=json.dumps(call["args"]),
                    id=call["id"],
                    index=index,
                )
                for index, call in enumerate(calls)
            ]
            chunks.append(
                AIMessageChunk(content="", id=message.id, tool_call_chunks=tool_chunks)
            )
        if isinstance(message, AIMessage) and message.usage_metadata:
            # Gemini sends the token counts with the last chunk.
            chunks[-1].usage_metadata = message.usage_metadata
        for chunk in chunks:
            yield ChatGenerationChunk(message=chunk)

    @override
    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        # The inherited version asks for the schema as a tool call. Gemini's
        # "json_schema" mode, which the agent uses, replies with JSON text that
        # a PydanticOutputParser reads: this does the same, with the same
        # parser and the same {"raw", "parsed", "parsing_error"} result.
        if not include_raw or not isinstance(schema, type):
            raise NotImplementedError("only include_raw=True with a Pydantic schema")
        parser: PydanticOutputParser[BaseModel] = PydanticOutputParser(
            pydantic_object=schema
        )
        parse = RunnablePassthrough.assign(
            parsed=itemgetter("raw") | parser, parsing_error=lambda _: None
        ).with_fallbacks(
            [RunnablePassthrough.assign(parsed=lambda _: None)],
            exception_key="parsing_error",
        )
        return {"raw": self} | parse

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        # The replies are scripted, so the tools change nothing: the fake model
        # only accepts them, which GenericFakeChatModel does not, and records
        # their names so a test can check what the real model would be told.
        self.bound_tools = [tool.name for tool in tools if isinstance(tool, BaseTool)]
        return self


def costing(
    text: str,
    input_tokens: int,
    output_tokens: int,
    tool_calls: Sequence[ToolCall] = (),
) -> AIMessage:
    """A model reply with what it cost in tokens, as Gemini reports it."""
    return AIMessage(
        content=text,
        tool_calls=list(tool_calls),
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
