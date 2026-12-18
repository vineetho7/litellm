import json
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import respx

import litellm

_URL: Final = "https://api.anthropic.com/v1/messages"
_MODEL: Final = "anthropic/claude-sonnet-4-5"
_SEARCH_ID: Final = "srvtoolu_deferred"
_QUERY: Final = "USD to PHP exchange rate"
_TOOLS: Final = (
    {"type": "web_search"},
    {
        "type": "function",
        "name": "exec_command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    },
)


def _sse(*events: Mapping[str, object]) -> bytes:
    return b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)


def _start(message_id: str) -> Mapping[str, object]:
    return {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 20, "output_tokens": 1},
        },
    }


def _tool_block(
    index: int, block: Mapping[str, object], arguments: Mapping[str, object]
) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": {**block, "input": {}}},
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(arguments)},
        },
        {"type": "content_block_stop", "index": index},
    )


def _end(stop_reason: str) -> tuple[Mapping[str, object], ...]:
    return (
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    )


def _client_call(index: int, call_id: str, cmd: str) -> tuple[Mapping[str, object], ...]:
    return _tool_block(index, {"type": "tool_use", "id": call_id, "name": "exec_command"}, {"cmd": cmd})


_SEARCH_STARTS_WITHOUT_RESULT: Final = _sse(
    _start("msg_a"),
    *_tool_block(0, {"type": "server_tool_use", "id": _SEARCH_ID, "name": "web_search"}, {"query": _QUERY}),
    *_client_call(1, "toolu_stage_one", "printf stage-one"),
    *_end("tool_use"),
)
_RESULT_ARRIVES_LATER: Final = _sse(
    _start("msg_b"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "web_search_tool_result",
            "tool_use_id": _SEARCH_ID,
            "content": [
                {
                    "type": "web_search_result",
                    "title": "Rate",
                    "url": "https://example.com/rate",
                    "encrypted_content": "abc",
                    "page_age": None,
                }
            ],
        },
    },
    {"type": "content_block_stop", "index": 0},
    *_client_call(1, "toolu_stage_two", "printf stage-two"),
    *_end("tool_use"),
)
_FINAL_ANSWER: Final = _sse(
    _start("msg_c"),
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "done"}},
    {"type": "content_block_stop", "index": 0},
    *_end("end_turn"),
)


def _stream(input_items: object) -> tuple[object, ...]:
    return tuple(
        litellm.responses(
            model=_MODEL, input=input_items, tools=list(_TOOLS), stream=True, api_key="mock_api_key", store=False
        )
    )


def _reply(content: bytes) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)


def _replayed(item: object) -> Mapping[str, object]:
    dumped: Final = item.model_dump()
    if dumped["type"] == "function_call":
        return {key: dumped[key] for key in ("type", "call_id", "name", "arguments")}
    return {key: value for key, value in dumped.items() if value is not None}


def _anthropic_blocks(request: httpx.Request) -> tuple[Mapping[str, object], ...]:
    messages: Final = json.loads(request.content)["messages"]
    return tuple(block for message in messages for block in message["content"] if isinstance(block, Mapping))


def test_streamed_deferred_web_search_result_completes_the_search_and_replays_without_an_unpaired_call(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_URL)
    prompt: Final = {"role": "user", "content": "Search and run stage one."}

    route.mock(return_value=_reply(_SEARCH_STARTS_WITHOUT_RESULT))
    first: Final = _stream([prompt])[-1].response
    assert [(item.type, item.status) for item in first.output if item.type == "web_search_call"] == [
        ("web_search_call", "in_progress")
    ]

    route.mock(return_value=_reply(_RESULT_ARRIVES_LATER))
    history: Final = (
        prompt,
        *(_replayed(item) for item in first.output),
        {"type": "function_call_output", "call_id": "toolu_stage_one", "output": "stage-one"},
    )
    second: Final = _stream(list(history))[-1].response
    completed: Final = [item for item in second.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in completed] == [(f"ws_{_SEARCH_ID}", "completed")]
    assert [source.url for source in completed[0].action.sources] == ["https://example.com/rate"]
    assert completed[0].action.query == _QUERY

    route.mock(return_value=_reply(_FINAL_ANSWER))
    follow_up: Final = (
        *history,
        *(_replayed(item) for item in second.output),
        {"type": "function_call_output", "call_id": "toolu_stage_two", "output": "stage-two"},
    )
    _stream(list(follow_up))
    blocks: Final = _anthropic_blocks(route.calls.last.request)
    unpaired: Final = [
        block
        for block in blocks
        if block.get("type") == "server_tool_use"
        and not any(
            other.get("type") == "web_search_tool_result" and other.get("tool_use_id") == block.get("id")
            for other in blocks
        )
    ]
    assert unpaired == []
    assert any(_QUERY in json.dumps(block) and "https://example.com/rate" in json.dumps(block) for block in blocks)


def test_an_in_progress_search_without_a_later_completion_is_still_replayed_as_a_pending_server_tool_call(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_URL)
    route.mock(return_value=_reply(_FINAL_ANSWER))
    _stream(
        [
            {"role": "user", "content": "Search."},
            {
                "type": "web_search_call",
                "id": f"ws_{_SEARCH_ID}",
                "status": "in_progress",
                "action": {"type": "search", "query": _QUERY},
            },
        ]
    )
    blocks: Final = _anthropic_blocks(route.calls.last.request)
    assert [block.get("id") for block in blocks if block.get("type") == "server_tool_use"] == [_SEARCH_ID]


def _message(message_id: str, content: Sequence[Mapping[str, object]], stop_reason: str) -> Mapping[str, object]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 30},
    }


def _json_reply(body: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(200, json=body)


def _complete(input_items: object) -> object:
    return litellm.responses(model=_MODEL, input=input_items, tools=list(_TOOLS), api_key="mock_api_key", store=False)


def _unpaired_server_tool_uses(blocks: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [
        block
        for block in blocks
        if block.get("type") == "server_tool_use"
        and not any(
            other.get("type") == "web_search_tool_result" and other.get("tool_use_id") == block.get("id")
            for other in blocks
        )
    ]


_PROMPT: Final = {"role": "user", "content": "Search and run stage one."}
_NON_STREAM_SEARCH_STARTS: Final = _message(
    "msg_a",
    (
        {"type": "server_tool_use", "id": _SEARCH_ID, "name": "web_search", "input": {"query": _QUERY}},
        {"type": "tool_use", "id": "toolu_stage_one", "name": "exec_command", "input": {"cmd": "printf stage-one"}},
    ),
    "tool_use",
)
_NON_STREAM_FINAL_ANSWER: Final = _message("msg_c", ({"type": "text", "text": "done"},), "end_turn")


def _non_stream_result(content: object) -> Mapping[str, object]:
    return _message(
        "msg_b",
        (
            {"type": "web_search_tool_result", "tool_use_id": _SEARCH_ID, "content": content},
            {"type": "tool_use", "id": "toolu_stage_two", "name": "exec_command", "input": {"cmd": "printf stage-two"}},
        ),
        "tool_use",
    )


def _stream_result(content: object) -> bytes:
    return _sse(
        _start("msg_b"),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "web_search_tool_result", "tool_use_id": _SEARCH_ID, "content": content},
        },
        {"type": "content_block_stop", "index": 0},
        *_client_call(1, "toolu_stage_two", "printf stage-two"),
        *_end("tool_use"),
    )


_VALID_RESULTS: Final = (
    {
        "type": "web_search_result",
        "title": "Rate",
        "url": "https://example.com/rate",
        "encrypted_content": "abc",
        "page_age": None,
    },
)
_ERROR_RESULT: Final = {"type": "web_search_tool_result_error", "error_code": "unavailable"}


def _history_after_first(first_output: Sequence[object]) -> tuple[Mapping[str, object], ...]:
    return (
        _PROMPT,
        *(_replayed(item) for item in first_output),
        {"type": "function_call_output", "call_id": "toolu_stage_one", "output": "stage-one"},
    )


def _follow_up(history: Sequence[Mapping[str, object]], second_output: Sequence[object]) -> list[Mapping[str, object]]:
    return [
        *history,
        *(_replayed(item) for item in second_output),
        {"type": "function_call_output", "call_id": "toolu_stage_two", "output": "stage-two"},
    ]


def test_non_streamed_deferred_web_search_result_completes_the_search_and_replays_without_an_unpaired_call(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_URL)

    route.mock(return_value=_json_reply(_NON_STREAM_SEARCH_STARTS))
    first: Final = _complete([_PROMPT])
    assert [(item.type, item.status) for item in first.output if item.type == "web_search_call"] == [
        ("web_search_call", "in_progress")
    ]

    route.mock(return_value=_json_reply(_non_stream_result(_VALID_RESULTS)))
    history: Final = _history_after_first(first.output)
    second: Final = _complete(list(history))
    completed: Final = [item for item in second.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in completed] == [(f"ws_{_SEARCH_ID}", "completed")]
    assert [source.url for source in completed[0].action.sources] == ["https://example.com/rate"]
    assert completed[0].action.query == _QUERY

    route.mock(return_value=_json_reply(_NON_STREAM_FINAL_ANSWER))
    _complete(_follow_up(history, second.output))
    blocks: Final = _anthropic_blocks(route.calls.last.request)
    assert _unpaired_server_tool_uses(blocks) == []
    assert any(_QUERY in json.dumps(block) and "https://example.com/rate" in json.dumps(block) for block in blocks)


def test_streamed_failed_deferred_web_search_result_marks_the_search_failed_and_replays_without_an_unpaired_call(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_URL)

    route.mock(return_value=_reply(_SEARCH_STARTS_WITHOUT_RESULT))
    first: Final = _stream([_PROMPT])[-1].response

    route.mock(return_value=_reply(_stream_result(_ERROR_RESULT)))
    history: Final = _history_after_first(first.output)
    second: Final = _stream(list(history))[-1].response
    finished: Final = [item for item in second.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in finished] == [(f"ws_{_SEARCH_ID}", "failed")]

    route.mock(return_value=_reply(_FINAL_ANSWER))
    _stream(_follow_up(history, second.output))
    assert _unpaired_server_tool_uses(_anthropic_blocks(route.calls.last.request)) == []


def test_non_streamed_failed_deferred_web_search_result_marks_the_search_failed_and_replays_without_an_unpaired_call(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_URL)

    route.mock(return_value=_json_reply(_NON_STREAM_SEARCH_STARTS))
    first: Final = _complete([_PROMPT])

    route.mock(return_value=_json_reply(_non_stream_result(_ERROR_RESULT)))
    history: Final = _history_after_first(first.output)
    second: Final = _complete(list(history))
    finished: Final = [item for item in second.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in finished] == [(f"ws_{_SEARCH_ID}", "failed")]

    route.mock(return_value=_json_reply(_NON_STREAM_FINAL_ANSWER))
    _complete(_follow_up(history, second.output))
    assert _unpaired_server_tool_uses(_anthropic_blocks(route.calls.last.request)) == []
