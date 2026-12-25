"""An agent that answers questions with the trader-helper tools. Needs: pip install 'trader-helper[agent]'.

It is a small LangGraph graph: the model, the tools it calls over MCP, and a check that sends an
answer back when it states a figure that no tool returned.
"""

import argparse
import asyncio
import json
import re
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from mcp import Client, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import Tool

PROMPT = (
    "You answer questions about options and markets with the tools provided. They place no orders and fetch "
    "no data: if a question needs either, say so instead of pretending. Get every figure from a tool and state "
    "it as the tool returned it, without doing arithmetic yourself. Answer briefly, in plain prose.")
STEPS = 25              # graph steps allowed for one question
CHECKS = 2              # times an answer is sent back for figures no tool returned
RESULT_LIMIT = 20_000   # characters of one tool result the model is shown
VERIFIER = "verifier"

_PLAIN = re.compile(r"\d+(?:\.\d+)?")
_GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")  # also reads 1,250 as one number
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")


@dataclass(frozen=True)
class Answer:
    text: str
    calls: list[tuple[str, dict[str, Any]]]  # this turn's tool calls, in order
    ungrounded: list[str]                    # figures in the text that no tool returned
    tokens: int


class State(MessagesState):
    checks: int             # times this turn's answer has been sent back
    ungrounded: list[str]


Graph = CompiledStateGraph[State, None, State, State]


def figures(text: str) -> list[str]:
    """The numbers written in prose, without thousands separators or list numbering."""
    return [found.replace(",", "") for found in _GROUPED.findall(_LIST_MARKER.sub("", text))]


def ungrounded(text: str, sources: str) -> list[str]:
    """Figures in `text` that match no number in `sources`, at the precision they are written to.

    Signs are ignored, and a share may be stated as a percent: 0.5114 in the sources grounds 51.1.
    """
    known = {float(figure.replace(",", "")) for pattern in (_PLAIN, _GROUPED) for figure in pattern.findall(sources)}
    missing: list[str] = []
    for figure in figures(text):
        value, slack = float(figure), 0.5 * 10 ** -len(figure.partition(".")[2]) + 1e-9
        if figure not in missing and not any(min(abs(k - value), abs(k * 100 - value)) <= slack for k in known):
            missing.append(figure)
    return missing


def _source(message: AnyMessage) -> str:
    """What a message adds to the figures an answer may state: questions, tool arguments and tool results."""
    if isinstance(message, AIMessage):
        return json.dumps([call["args"] for call in message.tool_calls])
    return "" if message.name == VERIFIER else str(message.text)


async def tools(client: Client) -> list[BaseTool]:
    """The MCP server's tools as LangChain tools. A failed call reaches the model as text, so it can try again."""
    def bridge(spec: Tool) -> BaseTool:
        async def call(**arguments: Any) -> str:
            result = await client.call_tool(spec.name, arguments)
            text = "\n".join(block.text for block in result.content if block.type == "text")
            if result.is_error:
                raise ToolException(text)
            extra = len(text) - RESULT_LIMIT
            return text if extra <= 0 else f"{text[:RESULT_LIMIT]}\n[truncated: {extra} more characters]"

        return StructuredTool.from_function(coroutine=call, name=spec.name, description=spec.description or "",
                                            args_schema=spec.input_schema, handle_tool_error=True)

    return [bridge(spec) for spec in (await client.list_tools()).tools]


def build(model: BaseChatModel, tools: Sequence[BaseTool],
          checkpointer: BaseCheckpointSaver[str] | None = None) -> Graph:
    """model -> tools -> model ... -> verify, which ends the turn or sends the answer back to the model."""
    bound = model.bind_tools(tools)

    async def call_model(state: State) -> dict[str, Any]:
        reply = await bound.ainvoke([SystemMessage(PROMPT), *state["messages"]])
        reason = reply.response_metadata.get("stop_reason")
        if reason in ("max_tokens", "refusal"):
            raise RuntimeError(f"the model stopped early: {reason}")
        return {"messages": [reply]}

    def verify(state: State) -> dict[str, Any]:
        *seen, answer = state["messages"]
        missing = ungrounded(str(answer.text), "\n".join(map(_source, seen)))
        if missing and state["checks"] < CHECKS:
            return {"checks": state["checks"] + 1, "messages": [HumanMessage(
                f"These figures are in no tool result: {', '.join(missing)}. Get each from a tool or leave it out.",
                name=VERIFIER)]}
        return {"ungrounded": missing}

    def after_model(state: State) -> str:
        reply = state["messages"][-1]
        return "tools" if isinstance(reply, AIMessage) and reply.tool_calls else "verify"

    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("verify", verify)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model)
    graph.add_edge("tools", "model")
    graph.add_conditional_edges("verify", lambda state: "model" if state["messages"][-1].type == "human" else END)
    return graph.compile(checkpointer=checkpointer)


@asynccontextmanager
async def session(model: BaseChatModel, server: MCPServer | StdioServerParameters | str | None = None,
                  memory: str | None = None) -> AsyncIterator[Graph]:
    """A graph connected to the MCP server, by default a subprocess of this package's own.

    With `memory`, each thread's conversation is kept in that SQLite file.
    """
    server = server or StdioServerParameters(command=sys.executable, args=["-m", "trader_helper.mcp_server"])
    try:
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(Client(server))
            saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(memory)) if memory else None
            yield build(model, await tools(client), saver)
    except BaseExceptionGroup as group:  # the MCP client's task groups wrap whatever the caller raised
        error: BaseException = group
        while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
            error = error.exceptions[0]
        raise error from None


async def ask(graph: Graph, question: str, thread: str | None = None) -> Answer:
    """Answer one question, continuing `thread` when the graph has memory."""
    config: RunnableConfig = {"recursion_limit": STEPS, "configurable": {"thread_id": thread or uuid4().hex}}
    try:
        state = await graph.ainvoke({"messages": [HumanMessage(question)], "checks": 0, "ungrounded": []}, config)
    except GraphRecursionError:
        raise RuntimeError(f"stopped after {STEPS} steps without an answer") from None
    messages = state["messages"]
    start = max(i for i, message in enumerate(messages) if message.type == "human" and message.name != VERIFIER)
    replies = [message for message in messages[start:] if isinstance(message, AIMessage)]
    return Answer(
        text=str(replies[-1].text),
        calls=[(call["name"], call["args"]) for reply in replies for call in reply.tool_calls],
        ungrounded=state["ungrounded"],
        tokens=sum(reply.usage_metadata["total_tokens"] for reply in replies if reply.usage_metadata))


def claude(model: str) -> BaseChatModel:
    return ChatAnthropic(model=model, max_tokens=16000, output_config={"effort": "medium"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trader-agent", description="Answer a question with the trader-helper tools.")
    parser.add_argument("question")
    parser.add_argument("--model", default="claude-opus-5-6")
    parser.add_argument("--thread", help="continue this named conversation")
    parser.add_argument("--memory", default="agent.sqlite", help="file that keeps the threads")
    args = parser.parse_args(argv)

    async def run() -> Answer:
        async with session(claude(args.model), memory=args.memory if args.thread else None) as graph:
            return await ask(graph, args.question, args.thread)

    try:
        answer = asyncio.run(run())
    except Exception as error:  # the model client fails in many ways; each is reported the same
        print(json.dumps({"error": str(error)}))
        return 1
    print(json.dumps({"answer": answer.text,
                      "tool_calls": [{"name": name, "arguments": arguments} for name, arguments in answer.calls],
                      "ungrounded": answer.ungrounded, "tokens": answer.tokens}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
