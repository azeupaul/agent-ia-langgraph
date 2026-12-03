from langchain_core.messages import ToolCall

from agent_ia_langgraph.agent import ToolRequested
from agent_ia_langgraph.evaluation import Case, Run, run_case
from tests.fakes import RecordingChatModel, costing


def test_a_chat_case_records_the_answer_the_tool_calls_and_the_cost() -> None:
    call = ToolCall(
        name="get_current_time", args={"timezone": "Asia/Tokyo"}, id="call_1"
    )
    model = RecordingChatModel(
        messages=iter(
            [
                costing("", 500, 20, tool_calls=[call]),
                costing("It is 23:10 in Tokyo.", 600, 15),
            ]
        )
    )
    case = Case(name="time-in-tokyo", kind="chat", request="What time is it in Tokyo?")

    run = run_case(case, model)

    # The real agent ran, with the real tools: the run keeps what the grading
    # needs, the answer, the calls the model asked for, and the whole cost.
    assert run == Run(
        answer="It is 23:10 in Tokyo.",
        tool_calls=[
            ToolRequested(name="get_current_time", args={"timezone": "Asia/Tokyo"})
        ],
        model_calls=2,
        input_tokens=1100,
        output_tokens=35,
    )
