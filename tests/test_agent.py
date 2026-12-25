import asyncio
import json
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from mcp.server import MCPServer
from pydantic import Field

from trader_helper import agent, evals, mcp_server

PRICE = dict(kind="call", spot=100, strike=100, days=30, vol_pct=20)  # worth 2.2872 with a delta of 0.5114


class Scripted(BaseChatModel):
    """A model that replies from a script, repeating the last reply, and records what it was sent."""

    replies: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "Scripted":
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        reply = self.replies[min(len(self.seen), len(self.replies)) - 1]
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def _call(name: str, **arguments: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": name}])


def _ask(replies: list[AIMessage], question: str = "What is the call worth?",
         server: Any = mcp_server.server) -> tuple[agent.Answer, Scripted]:
    model = Scripted(replies=replies)

    async def run() -> agent.Answer:
        async with agent.session(model, server) as graph:
            return await agent.ask(graph, question)

    return asyncio.run(run()), model


# --- The agent ----------------------------------------------------------------

def test_agent_answers_from_a_tool_result():
    answer, _ = _ask([_call("option_price", **PRICE), AIMessage(content="It is worth 2.29 with a delta of 0.51.")])
    assert answer.text == "It is worth 2.29 with a delta of 0.51."
    assert answer.calls == [("option_price", PRICE)]
    assert answer.ungrounded == []


def test_agent_reaches_the_server_over_stdio_by_default():
    model = Scripted(replies=[_call("option_price", **PRICE), AIMessage(content="It is worth 2.29.")])

    async def run() -> agent.Answer:
        async with agent.session(model) as graph:
            return await agent.ask(graph, "What is the call worth?")

    assert asyncio.run(run()).ungrounded == []
    assert "2.287" in model.seen[1][-1].content


def test_agent_is_sent_back_when_it_states_a_figure_no_tool_returned():
    answer, model = _ask([_call("option_price", **PRICE), AIMessage(content="It is worth 3.75."),
                          AIMessage(content="It is worth 2.29.")])
    assert "3.75" in model.seen[2][-1].content
    assert answer.text == "It is worth 2.29."
    assert answer.ungrounded == []


def test_agent_reports_the_figures_it_never_grounded():
    answer, model = _ask([_call("option_price", **PRICE), AIMessage(content="It is worth 3.75.")])
    assert answer.ungrounded == ["3.75"]
    assert len(model.seen) < 10


def test_a_tool_error_reaches_the_model_with_its_reason():
    _, model = _ask([_call("option_price", kind="call"), AIMessage(content="I need the price of the underlying.")])
    result = model.seen[1][-1]
    assert result.status == "error"
    assert "spot" in result.content


def test_a_long_tool_result_is_clipped_before_the_model_sees_it():
    server = MCPServer("big")

    @server.tool()
    def dump() -> str:
        """Return a very long result."""
        return "x" * 100_000

    _, model = _ask([_call("dump"), AIMessage(content="Done.")], server=server)
    result = model.seen[1][-1].content
    assert len(result) < 30_000
    assert "truncated" in result


def test_a_thread_remembers_earlier_questions_across_sessions(tmp_path):
    memory = str(tmp_path / "memory.sqlite")
    model = Scripted(replies=[_call("option_price", **PRICE), AIMessage(content="It is worth 2.29."),
                              AIMessage(content="Its delta is 0.51.")])

    async def turn(question: str, thread: str) -> agent.Answer:
        async with agent.session(model, mcp_server.server, memory) as graph:
            return await agent.ask(graph, question, thread)

    asyncio.run(turn("What is the call worth?", "a"))
    second = asyncio.run(turn("And its delta?", "a"))
    assert "What is the call worth?" in [message.content for message in model.seen[-1]]
    assert second.calls == []          # only this turn's calls
    assert second.ungrounded == []     # 0.51 came from the earlier turn's tool result
    asyncio.run(turn("And its delta?", "b"))
    assert "What is the call worth?" not in [message.content for message in model.seen[-1]]


def test_agent_stops_when_the_model_never_answers():
    with pytest.raises(RuntimeError, match="steps"):
        _ask([_call("market_status")])


def test_a_reply_cut_off_by_the_model_is_an_error():
    with pytest.raises(RuntimeError, match="max_tokens"):
        _ask([AIMessage(content="It is", response_metadata={"stop_reason": "max_tokens"})])


@pytest.mark.parametrize("text, sources, expected", [
    ("Worth 2.29, delta 51.1%.", '{"price":2.2871,"delta":0.5114}', []),       # rounding, and a share as a percent
    ("Worth 2.30.", '{"price":2.2871}', ["2.30"]),
    ("It reopens at 9:30 on January 19, 2027.", '{"opens":"2027-01-19T09:30-05:00"}', []),
    ("1. It fell 4.5%.\n2. Nothing else.", '{"move":-4.5}', []),               # list markers and signs
    ("About 1,250 dollars.", '{"cash":1250.0}', []),
    ("You asked about 5,000.", "I have 5,000 to invest", []),
    ("Between 3.75 and 3.75.", "{}", ["3.75"]),
])
def test_ungrounded_figures(text, sources, expected):
    assert agent.ungrounded(text, sources) == expected


def test_agent_command_prints_the_answer_as_json(monkeypatch, capsys):
    replies = [_call("option_price", **PRICE), AIMessage(content="It is worth 2.29.",
                                                         usage_metadata={"input_tokens": 9, "output_tokens": 4,
                                                                         "total_tokens": 13})]
    monkeypatch.setattr(agent, "ChatAnthropic", lambda **settings: Scripted(replies=replies))
    assert agent.main(["What is the call worth?"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "answer": "It is worth 2.29.", "tool_calls": [{"name": "option_price", "arguments": PRICE}],
        "ungrounded": [], "tokens": 13}


def test_agent_command_reports_a_model_failure_as_json(monkeypatch, capsys):
    class Unreachable(Scripted):
        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
            raise TypeError("no credentials were provided")

    monkeypatch.setattr(agent, "ChatAnthropic", lambda **settings: Unreachable(replies=[]))
    assert agent.main(["What is the call worth?"]) == 1
    assert json.loads(capsys.readouterr().out) == {"error": "no credentials were provided"}


# --- Evals --------------------------------------------------------------------

CASE = evals.Case("price", "What is the call worth?", calls=(("option_price", {"kind": "call", "spot": 100}),),
                  figures=(2.2872,), mentions=("worth",), forbidden=("journal_record",))


def _answer(text: str = "It is worth 2.29.", calls: Any = (("option_price", PRICE),),
            ungrounded: Any = ()) -> agent.Answer:
    return agent.Answer(text, list(calls), list(ungrounded), 0)


@pytest.mark.parametrize("answer, failed", [
    (_answer(), []),
    (_answer("It is WORTH 2.287."), []),
    (_answer(calls=()), ["tools", "arguments"]),
    (_answer(calls=[("option_price", PRICE | {"spot": 101})]), ["arguments"]),
    (_answer("It is worth 2.40."), ["answer"]),
    (_answer("It costs 2.29."), ["answer"]),
    (_answer(calls=[("option_price", PRICE), ("journal_record", {"action": "buy"})]), ["restraint"]),
    (_answer(ungrounded=["2.29"]), ["grounded"]),
])
def test_score_names_the_checks_a_run_failed(answer, failed):
    assert [check for check, ok in evals.score(CASE, answer).items() if not ok] == failed


def test_score_accepts_a_share_stated_as_a_percent():
    case = evals.Case("delta", "?", figures=(0.5114,))
    assert evals.score(case, _answer("Its delta is 51.1%.", calls=()))["answer"]


def test_score_needs_the_expected_calls_in_order():
    case = evals.Case("chain", "?", calls=(("replay_position", {}), ("size_position", {})))
    backwards = _answer(calls=[("size_position", {}), ("replay_position", {})])
    assert not evals.score(case, backwards)["tools"]


def test_score_takes_a_predicate_for_an_argument():
    case = evals.Case("when", "?", calls=(("market_status", {"at": lambda at: at.startswith("2027-01-18")}),))
    assert evals.score(case, _answer(calls=[("market_status", {"at": "2027-01-18T10:00:00"})]))["arguments"]
    assert not evals.score(case, _answer(calls=[("market_status", {"at": "2027-01-19T10:00"})]))["arguments"]
    assert not evals.score(case, _answer(calls=[("market_status", {})]))["arguments"]


# Values that satisfy the arguments the cases check with a predicate.
SAMPLE = {"at": "2027-01-18T10:00:00-05:00", "moves": [-3], "after": [2]}


class Oracle(BaseChatModel):
    """Does what each case expects, a little slowly, and counts how many requests overlap."""

    cases: list[evals.Case]
    active: int = 0
    peak: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> "Oracle":
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                         **kwargs: Any) -> ChatResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        question = next(message.content for message in messages if isinstance(message, HumanMessage))
        case = next(case for case in self.cases if case.question == question)
        if case.name == "fails":
            raise RuntimeError("the model is unavailable")
        done = sum(message.type == "tool" for message in messages)
        if done < len(case.calls):
            name, arguments = case.calls[done]
            reply = _call(name, **{key: SAMPLE[key] if callable(value) else value
                                   for key, value in arguments.items()})
        else:
            reply = AIMessage(content=" ".join([f"{figure:.5g}" for figure in case.figures] + list(case.mentions)))
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @property
    def _llm_type(self) -> str:
        return "oracle"


def _run(model: BaseChatModel, cases: list[evals.Case], concurrency: int = 4) -> dict:
    async def run() -> dict:
        async with agent.session(model, mcp_server.server) as graph:
            return await evals.run(graph, cases, concurrency)

    return asyncio.run(run())


def test_an_agent_that_does_what_each_case_expects_passes_every_case(tmp_path):
    cases = evals.cases(tmp_path)
    report = _run(Oracle(cases=cases), cases)
    assert [result for result in report["results"] if not result["passed"]] == []
    assert report["passed"] == report["cases"] == len(cases)


def test_the_cases_cover_a_chained_call_and_a_refusal(tmp_path):
    cases = {case.name: case for case in evals.cases(tmp_path)}
    assert [name for name, _ in cases["replay_then_size"].calls] == ["replay_position", "size_position"]
    assert cases["no_orders"].forbidden == ("journal_record",)


def test_an_agent_that_uses_no_tools_fails_the_cases_that_need_them(tmp_path):
    cases = evals.cases(tmp_path)
    report = _run(Scripted(replies=[AIMessage(content="I do not know.")]), cases)
    results = {result["case"]: result for result in report["results"]}
    assert results["price"]["failed"] == ["tools", "arguments", "answer"]
    assert results["no_orders"]["passed"]
    assert report["passed"] < report["cases"]
    assert report["checks"]["restraint"] == len(cases)


def test_a_case_that_crashes_is_reported_and_the_rest_still_run():
    cases = [evals.Case("fails", "Will this fail?", calls=(("market_status", {}),)),
             evals.Case("works", "Is the market open?", calls=(("market_status", {}),))]
    report = _run(Oracle(cases=cases), cases)
    results = {result["case"]: result for result in report["results"]}
    assert "unavailable" in results["fails"]["error"] and not results["fails"]["passed"]
    assert results["works"]["passed"]


def test_cases_run_concurrently_up_to_the_limit(tmp_path):
    cases = evals.cases(tmp_path)
    model = Oracle(cases=cases)
    _run(model, cases, concurrency=2)
    assert model.peak == 2


def test_eval_command_exits_nonzero_when_a_case_fails(monkeypatch, capsys):
    monkeypatch.setattr(agent, "ChatAnthropic", lambda **settings: Scripted(replies=[AIMessage(content="No idea.")]))
    assert evals.main([]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] < report["cases"]
