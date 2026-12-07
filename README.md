# agent-ia-langgraph

A learning project to rebuild an AI agent with [LangGraph](https://github.com/langchain-ai/langgraph), and to compare it with the same agent built **without a framework**: [simple-agent-ia](https://github.com/azeupaul/simple-agent-ia).

The goal is not only to use LangGraph, but to see, for each mechanism, what the framework replaces, what it hides and what it adds. The agent stays the same: a terminal chat with Gemini, the same tools (`get_current_time`, `calculate`, `write_note` with human confirmation) and, where possible, the same commands. Some features, such as `/tasks`, are there to show a mechanism rather than to be useful on their own.

## Status

Step 7 is done, and with it the port of the framework-free project: a terminal chat with Gemini that remembers the conversation and uses three tools, `get_current_time`, `calculate` and `write_note`. The graph loops between the model and the tools, and pauses before `write_note` until the user approves or declines the call. The reply is printed as it is generated, and `/trace` shows the model calls, their tokens and the tool calls. Past a token threshold, the old turns are replaced by a summary, sent in the system prompt. `/tasks` asks the model for the tasks of the conversation, as a validated Pydantic object. `/plan` splits a request into steps, has the plan approved, runs each step with the agent, and revises the steps left after each one.

The first step beyond the framework-free project is done too: `uv run agent-eval` runs a set of cases with Gemini, several times each, grades what the agent did with code and with a model as a judge, and writes a dated report. It has already found, measured and fixed a fault of the replanner.

## Without a framework → LangGraph

One row per mechanism, completed at each step.

| Mechanism | Without a framework | LangGraph |
|---|---|---|
| Calling Gemini | The [Google Gen AI SDK](https://github.com/googleapis/python-genai) (`google-genai`), called directly | [`langchain-google-genai`](https://github.com/langchain-ai/langchain-google), which wraps the same `google-genai` SDK |
| Dependencies | 3 direct dependencies, 28 packages installed | 4 direct dependencies, 49 packages installed |
| Conversation memory | `Agent._history`, a list the agent appends to and sends on every call | The graph state (`MessagesState`), saved by a checkpointer (`InMemorySaver`) under a `thread_id`. `chat` sends only the new message: the graph reloads the rest |
| Adding a message | `self._history.append(...)` | The node returns `{"messages": [reply]}`, and the `add_messages` reducer appends it to the state |
| System prompt | `system_instruction` in the request config | A `SystemMessage` put first in the messages, in the node, and never stored. `langchain-google-genai` turns it into `system_instruction` |
| A failed turn | Nothing to undo: a turn is committed only once it completes | Each step is checkpointed as it ends, so a failed turn leaves its messages behind. LangGraph keeps **every checkpoint** of a thread: `chat` goes back to the one before the turn with `update_state(checkpoint_before, None)`, which brings back the whole state, even the messages a summary removed. Steps 1 to 4 removed the turn's messages one by one, which could not bring back removed ones |
| Reading the history | A list of `Content` with parts. Displaying it joined the streamed text pieces and skipped the parts that only carried a thought signature | `graph.get_state(config).values["messages"]`. `message.text` joins the text blocks, so the display needs no special handling |
| Reset | `self._history = []`: the conversation is deleted | A new `thread_id`: the previous conversation stays in the checkpointer, unread |
| Retries | None: an API error fails the turn at once | `ChatGoogleGenerativeAI` makes up to 6 attempts by default (`max_retries=6`, where 1 means no retry) before raising |
| Test double | A fake Gemini client that replays scripted streams | `RecordingChatModel`, a `GenericFakeChatModel` that also records the messages of each call, accepts tools, and streams like Gemini: the base class rejects a list of content blocks and drops tool calls when it streams |
| Declaring a tool | A home-made `@tool` decorator, with its own docstring parser and JSON schema builder | `@tool(parse_docstring=True)` from `langchain-core`: the text before `Args:` describes the tool, each `Args:` line describes a parameter. Without `parse_docstring`, the parameters get no description at all, and a test checks that none is missing |
| Telling the model about the tools | `ToolRegistry.declarations`, a list of `FunctionDeclaration` in the request config | `model.bind_tools(tools)`, which returns a new runnable that sends them with every call |
| Running a requested tool | `Agent._run_tool`, which finds the tool in the `ToolRegistry` and calls it | `ToolNode`, a ready-made node that runs the calls of the last `AIMessage` and returns one `ToolMessage` per call |
| Several calls in one reply | A `for` loop: one call after the other | `ToolNode` runs them in parallel, in a single graph step |
| The tool loop | A `for` loop over `max_iterations`, which stops when the reply has no function call | Two edges: `tools_condition` goes to `tools` if the reply asks for tools, to `END` otherwise, and `tools` always goes back to `call_model` |
| A failing tool | `_run_tool` never raises: the error goes back to the model as `{"error": ...}` | `ToolNode(..., handle_tool_errors=True)`: the error goes back as a `ToolMessage` with `status="error"`. **By default, `ToolNode` only reports invalid arguments, and raises any other error**, which would end the turn |
| Too many model calls | `max_iterations` counts the model calls, then a `RuntimeError` | `recursion_limit` counts graph steps, not model calls. Each model call takes three steps (model, review, tools) and the last one only the first, plus one step for the summary at the start of the turn, so n calls take 3n - 1 steps and `recursion_limit = 3 * max_iterations`. Past it, LangGraph raises `GraphRecursionError`, and `chat` cancels the turn. Each new node changed the formula: two tests caught it each time. The default limit is high enough to let a looping model run for a long while |
| Thought signatures | The model's parts are kept exactly as they are, so that Gemini 3 finds its signatures on the next call | Nothing to do: `langchain-google-genai` keeps them in the `AIMessage` and sends them back |
| Streaming the reply | `chat_stream`, a generator over `generate_content_stream`, which yields the text parts and rebuilds the whole reply for the history | `graph.stream(..., stream_mode="messages")`: LangGraph catches the model's tokens through its callbacks, even though the node calls `invoke`. The node does not change |
| What gets streamed | Only the model's text: the agent controls the call | **Every node's messages**, tool results included. The agent keeps the chunks whose `langgraph_node` metadata is `call_model`: a test checks it, after the chat printed a tool result as the model's reply |
| Tracing | `AgentObserver`, an interface with one callback per event (`on_tool_call`, `on_usage`...), and a `ConsoleTracer` that prints them | `stream_mode="updates"` gives each node's update as it ends. The agent turns them into events (`ModelCalled`, `ToolRequested`, `ToolDone`) in the **same stream** as the text: one generator replaces the observer |
| Token usage | Read from the response's `usage_metadata` and sent to `on_usage` | `AIMessage.usage_metadata`, filled by `langchain-google-genai`, in a `ModelCalled` event |
| `Ctrl+C` while the reply is printed | The generator stops in the SDK's stream, and the turn is never committed | The chat closes the stream: `GeneratorExit` reaches the agent's generator, which cancels the turn. Going back to the checkpoint before the turn also drops the model's reply when it is still a **pending write**, shown by `get_state` but not saved |
| One path to the graph | — | `chat` and `resume` read the stream to its end: `invoke` is no longer used, so the two cannot drift apart |
| Hosted tracing | — | LangSmith, the LangChain tracing service, traces every run once its environment variables are set. It sends the conversations to an external service, so this project does not turn it on |
| Summarizing the history | `_summarize_history` at the **end** of a turn, past `MAX_CONTEXT_TOKENS` of total prompt | A `summarize_history` node at the **start** of each turn, written by hand as in LangGraph's docs. LangChain also offers `trim_messages`, which cuts without summarizing, and the `langmem` package a ready-made `SummarizationNode` |
| Where the summary lives | Two messages in the history: the summary as a user message, and an acknowledgement from the model | A `summary` key in the graph state, joined to the system prompt on every call: no fake messages. `langchain-google-genai` keeps only the first `SystemMessage`, so the summary goes into it |
| When to summarize | When the last prompt passed the threshold, fixed costs included: with a low threshold, it summarized on **every** turn | When the turns a summary can remove pass the threshold, counted locally with `count_tokens_approximately`. Neither the system prompt, the tools nor the summary count, so a summary is never needed again right after one |
| A failed summary | Caught: the history stays as it is, and an observer event reports it | Caught with `Exception` in the node, so `Ctrl+C` still cancels the turn. The node reports it with `get_stream_writer()`, LangGraph's `custom` stream mode: a node can emit its own events |
| Structured output | `response_mime_type="application/json"` and `response_json_schema=schema.model_json_schema()` in the request, then `model_validate_json` by hand: the SDK's `response.parsed` returns `None` silently on a bad reply | `model.with_structured_output(schema, method="json_schema", include_raw=True)`: the same Gemini mode, wrapped. It returns the raw reply, the parsed object, and the parsing error, so a bad reply is never silent |
| A reply that breaks the schema's rules | A loop: the model gets its own reply and the validation problems, up to 3 attempts | The same loop, by hand, around `with_structured_output`. The `langchain` package has it built in: `create_agent(response_format=ToolStrategy(schema, handle_errors=True))` sends the validation error back to the model. It is not used here: `create_agent` is a ready-made agent that would replace the graph this project builds, and `ToolStrategy` goes through tool calling rather than Gemini's native JSON mode. `with_retry` would only retry blindly |
| Testing structured output | The fake Gemini client returns the scripted JSON | `RecordingChatModel.with_structured_output` mimics Gemini's `json_schema` mode with the same `PydanticOutputParser`. The inherited version asks for the schema as a **tool call**: the tests would have checked another path than Gemini's |
| Asking the user before a tool runs | A `confirm` callback, called by `_run_tool` in the middle of the loop: the loop waits for the answer | `interrupt` in a `review_tool_calls` node: the graph **stops**, saves its state, and `chat` returns an `ApprovalRequest`. `resume` goes on with `Command(resume=approved_ids)`. The pause outlives the call, so it could last hours with a persistent checkpointer |
| A resumed node | Nothing is replayed: the loop just goes on | LangGraph runs the interrupted node **again from its start**. With the question inside the tool, an approved note was written twice: the review node only asks, and a test checks that each call runs at most once |
| Which tools need approval | `requires_confirmation=True` on the tool | `TOOLS_TO_CONFIRM` next to the tools, passed to `Agent(confirm_tools=...)`. A test checks that `write_note` is in it: forgetting it in `main` once let a note be written without asking |
| A declined call | `_run_tool` returns `{"error": "The user declined..."}` | The review writes the declined ids in the state, and a `ToolNode` wrapper (`wrap_tool_call`) returns a `ToolMessage` with `status="error"` instead of running the tool |
| Cancelling a paused turn | Nothing to cancel: the loop never stops | `cancel()` removes the turn's messages, which also drops the pending question. It does nothing when no turn is paused, checked with `get_state(config).interrupts` |
| Making a plan | `Agent.plan()`, a call to `extract` with the `Plan` schema and its own instruction | The same `extract`, in the `plan` node of a **second graph**, `PlanRunner`'s, with its own state and checkpointer |
| Approving a plan | The chat asks before running anything | `interrupt(plan)` in a `review_plan` node, then `Command(goto="start_step")` or `Command(goto="__end__")`: the node chooses where the graph goes, with no conditional edge |
| Running a step | A normal turn of `chat_stream`, whose message repeats the whole plan | The agent's graph, compiled **without a checkpointer** (`Agent.as_subgraph()`) and invoked in the `execute_step` node. The step starts from scratch, with the goal and what the steps done found. Its messages are saved in the plan's checkpoint, not in the chat's |
| Revising the plan | Never: the steps run as planned, even when one reveals something unexpected | A `replan` node after each step asks for a `Replan`: the final answer, or the steps left, rewritten from what was found. A Pydantic validator requires exactly one of the two. `max_steps_run` stops a replanner that never ends |
| What the conversation keeps | Every step message, stored as a **user message** the user never typed | Only the request and the final answer, added with `update_state` (`Agent.remember`). A failed or dropped plan leaves nothing |
| Approving a tool in a step | The `confirm` callback, as in any turn | The `interrupt` of the agent's graph goes up to the plan's graph, which pauses. On resume, LangGraph runs `execute_step` **again from its start**, and the agent's graph goes on where it stopped: what must happen once, such as announcing the step, lives in a node of its own, `start_step` |
| Tracing a plan | `/trace`, as for any turn | `subgraphs=True` streams the updates of the agent's graph inside a step, with a namespace (`ns`) telling where they come from. The plan and the replans call the model through `extract`, with no update to trace: their calls are counted from the `messages` stream, where each reply ends with a piece marked `chunk_position="last"` |
| Saving a plan | Nothing to save: a plan lives in a local variable | The `Plan`, its steps and their results are saved by the checkpointer. LangGraph warns that a future version will refuse to read back types it does not know. In that strict mode, it allows the types that appear in the state's schema, so `plan: Plan` must stay typed: the tests run in strict mode (`LANGGRAPH_STRICT_MSGPACK=true`, set in `tests/conftest.py`) |
| Evaluating the answers | None: 167 tests checked the mechanics of the agent, not what the model does with it | `agent-eval`, written by hand: cases in TOML, each run several times with Gemini, graded by code and by a model as a judge, in a dated Markdown report. Nothing goes to an external service |
| Comparing tool calls | — | Our own check, in a dozen lines: each expected call must be in the trajectory, with at least its expected arguments, in any order. LangChain's `agentevals` offers it, with more modes, but brought 11 packages, OpenAI's SDK among them, and was at version 0.0.9 |
| A model as a judge | — | `extract` with a `Verdict` schema, on an agent of its own that sees the tools but cannot call them. Before trusting it, `agent-eval --judge` checks it against plans labelled by a person |

The framework does not replace the call to Gemini: it wraps it. `langgraph` builds on `langchain-core`, which provides the shared building blocks (messages, tools, chat models), while ready-made components such as `ToolNode` live in a separate package, `langgraph-prebuilt`.

## How it works

```
graph.invoke({"messages": [HumanMessage("What time is it in Tokyo?")]}, config)
   │  the checkpointer reloads the thread, add_messages appends the question
   ▼
START ──► summarize_history ──► call_model ──tools_condition──► END   (the reply asks for no tool)
                                    ▲              │
                                    │              ▼          (the reply asks for tools)
                                    │       review_tool_calls (pauses if a call needs approval)
                                    │              │
                                    │              ▼
                                    └────────── tools
```

1. `summarize_history` does nothing below the threshold. `call_model` sends `[SystemMessage, *messages]` to the model, which replies with an `AIMessage` whose `tool_calls` ask for `get_current_time(timezone="Asia/Tokyo")`.
2. `tools_condition` sees the `tool_calls` and goes to `review_tool_calls`. No call needs approval, so it goes on to `tools`. `ToolNode` runs the tool and returns a `ToolMessage` with the result, linked to the call by its id.
3. Back to `call_model`: the model now has the result, and replies with text. `tools_condition` goes to `END`.

Each step is saved by the checkpointer, and `add_messages` appends each new message to the state.

| Piece | Role |
|---|---|
| State | `MessagesState`, a dictionary with a `messages` list, plus `declined`, the ids of the calls the user declined at the last review, and `summary`, the summary of the removed turns. The input stays a plain `MessagesState` (`input_schema`) |
| Nodes | `summarize_history`, which summarizes the old turns past the threshold, `call_model`, a function that receives the state and returns an **update**, not the whole state, `review_tool_calls`, which asks for approval, and `tools`, a ready-made `ToolNode` |
| Reducer | `add_messages`: merges the update into the state. It appends new messages and removes those named by a `RemoveMessage` |
| Edges | `START → summarize_history → call_model`, a conditional edge `call_model → review_tool_calls or END` (`tools_condition`, with a path map), then `review_tool_calls → tools → call_model` |
| Checkpointer | `InMemorySaver`: saves the state after each step, per `thread_id` |

Without tools, the agent builds a simpler graph, `START → call_model → END`, and the model is not told about any tool.

| File | Role |
|---|---|
| `agent.py` | `Agent`: builds the graph, and exposes `chat`, `resume`, `cancel`, `extract`, `history`, `summary` and `reset`, plus `as_subgraph`, `remember` and `trace` for the plans. `ApprovalRequest`: the calls waiting for approval |
| `tools.py` | The tools, `build_tools(notes_dir)`, which gives them to the agent, and `TOOLS_TO_CONFIRM` |
| `tasks.py` | `Task` and `TaskList`, the schema of `/tasks`, ported as is from the framework-free project |
| `planning.py` | `Plan`, `Step` and `Replan`, the schemas of `/plan`, and `PlanRunner`, the graph that plans, runs and revises |
| `cli.py` | `ChatCli`, the terminal chat loop, and `main`, which assembles the model, the tools, the agent and the chat |
| `evaluation.py` | The cases, a run with the real agent, the grading by code and by the judge, the summary and the report, and the check of the judge |
| `eval_cli.py` | `agent-eval`, the command line of the evaluation |

### Tools

| Tool | What it does |
|---|---|
| `get_current_time(timezone)` | The current date and time in an IANA timezone, in ISO 8601 |
| `calculate(expression)` | Evaluates an arithmetic expression: numbers, `+ - * / // % **` and parentheses |
| `write_note(title, content)` | Saves a Markdown note in the `notes/` folder, after the user's approval |

Each tool is a function with `@tool(parse_docstring=True)`. Its docstring is written **for the model**: it says what the tool does, when to use it, and what each parameter expects.

`calculate` never runs `eval`. It parses the expression into a syntax tree with `ast`, and evaluates only numbers and arithmetic operators. It also refuses results of more than 1000 digits, checked **before** computing a power (`9 ** 9 ** 9` would take minutes), and results that are infinite or complex. Its errors go back to the model, which can fix the expression.

`write_note` is a method of `NoteStore`, which holds the notes folder, so the tests give it a temporary folder. A title is checked against an allowlist (1 to 50 letters, digits, spaces, `_` or `-`): with no dot or slash, a note cannot leave its folder. The content is limited to 10,000 characters, and an existing note is never overwritten (the file is opened in `"x"` mode). Nothing is written, not even the folder, if a check fails.

### Approving a tool call

```
You: Note that the meeting is on Thursday at 10
[approval] The model wants to run write_note(title='Meeting Thursday', content='…')
Allow it? [y/N]
```

1. The model asks for `write_note`. `review_tool_calls` collects the calls to the tools of `TOOLS_TO_CONFIRM` and calls `interrupt(calls)`: the graph stops and saves its state.
2. `chat` finds `__interrupt__` in the result and returns an `ApprovalRequest` instead of a reply.
3. The chat asks about each call (no is the default) and calls `resume` with the ids of the approved calls.
4. LangGraph runs `review_tool_calls` again: this time `interrupt` returns the ids, and the node writes the declined ones to the state.
5. `ToolNode` runs the approved calls. Its wrapper answers each declined call with a refusal, so the model gets a result for every call it asked for.

The calls of one reply are reviewed together, with one question each. `Ctrl+C` or `Ctrl+D` at a question cancels the whole turn.

### Gemini 3 replies

With Gemini 3, `AIMessage.content` is a list of content blocks such as `{"type": "text", "text": "..."}`, not a string. The agent reads the reply with `message.text`, which joins the text blocks and ignores the others.

### A failed turn

If a model call fails, the model calls too many tools in a row (`GraphRecursionError`), or the user presses `Ctrl+C` during a request, `chat` or `resume` raises the error and leaves the conversation as it was before the turn:

- Before the turn, `chat` notes the address of the current checkpoint (`get_state(config).config`). After a failure, `update_state(that_address, None)` makes a new checkpoint with its values: the messages, the summary and the rest of the state. What the turn added, removed or left pending is gone.
- Before the first turn, the thread has no checkpoint to go back to: the agent starts a new thread, which is just as empty.
- A paused turn keeps that address, so a failure after `resume` also cancels the whole turn.
- `except BaseException` covers `KeyboardInterrupt`, which is not an `Exception`.

LangGraph keeps the input on purpose: it can retry the unfinished node with `graph.invoke(None, config)`. A chat would rather cancel the turn and let the user type again; long tasks, such as plans, may prefer to resume.

### Streaming and tracing

`chat_stream` and `resume_stream` run the graph with `stream_mode=["messages", "updates", "custom"]` and yield the turn's events, in the order they happen:

| Event | When |
|---|---|
| `TextChunk` | A piece of the model's reply, as it is generated |
| `ModelCalled` | A model call has ended: its number in the stream and its tokens |
| `ToolRequested` | The model asks for a tool call |
| `ToolDone` | A tool call has run, failed, or was declined |
| `HistorySummarized` or `SummaryFailed` | The summary node has replaced the old turns, or failed: sent by the node itself, in the `custom` mode |
| `Reply` or `ApprovalRequest` | The turn ends, or pauses for approval: always the last event |

```
You: /trace
[trace on]
You: What time is it in Tokyo?
    <-- model call #1: 599 tokens in, 20 out
    --> get_current_time(timezone='Asia/Tokyo')
    <-- get_current_time ok: 2026-12-01T23:49:33.365049+09:00
AI: It is 23:49 in Tokyo.
    <-- model call #2: 666 tokens in, 12 out
```

The agent yields every event, and the chat chooses what to print: the text always, the rest with `/trace`. The trace also shows the cost of memory: the second call sends the whole conversation again, tool request and result included.

Closing the stream before its end cancels the turn, so the chat closes it in a `finally`, even on `Ctrl+C`. The last events are yielded outside the agent's `try`: closing the stream once the reply is given keeps the turn.

### History summary

Since the whole conversation is sent on every call, a long one costs more on every turn. With `MAX_HISTORY_TOKENS` set, `summarize_history` checks the conversation at the start of each turn:

```
before:  [turn 1] [turn 2] [turn 3] [turn 4: new message]
after:   summary of turns 1-2 (in the state)   [turn 3] [turn 4]
```

1. The old turns are those before the `keep_recent_turns` last ones (2 by default, the new message included). A turn starts with a user message, so a tool call is never cut from its result.
2. If they pass the threshold, they are sent to the model as a transcript (`get_buffer_string`), after the previous summary if any. The model has no tools for this call.
3. The node returns the new summary and a `RemoveMessage` for each old message. The previous summary is part of the new one: there is only ever one.
4. `call_model` joins the summary to the system prompt. `/history` shows it first, as `[summary]`.

```
You: What can you tell me about my city?
    ~~> history summarized: 6 messages replaced, 5 kept
```

In a real run, the first model call went from 746 tokens in at the end of turn 3 to 634 at the start of turn 4, though the conversation had grown, and the model still knew the facts of the removed turns.

### Structured output

`Agent.extract()` asks the model a question about the conversation and gets the answer as a Pydantic object instead of free text, so that code can use it:

```python
task_list = agent.extract(TaskList.INSTRUCTION, TaskList)
for task in task_list.tasks:
    print(task.priority, task.title, task.due)
```

```
You: This week I really must send the report before Friday, and call the plumber.
You: Oh, and if I have time, buy light bulbs.
You: /tasks
Tasks (3):
  [high]   Send the report (before Friday)
  [medium] Call the plumber
  [low]    Buy light bulbs
```

- The request is the summary, the conversation, then the instruction, with `EXTRACT_INSTRUCTION` instead of the chat's system prompt. It goes to the model without tools, outside the graph: it is a question about the conversation, not a turn of it, so nothing is saved.
- `with_structured_output` sends the JSON Schema that Pydantic generates from the model. The field descriptions are part of it, so they are a prompt: "Use medium when the user gave no clue" is how the model picks a priority. A deadline stays in the user's words, since the model does not know today's date.
- The schema constrains the shape of the JSON, not every Pydantic rule. When validation fails, the model gets its own reply and the problems, and tries again, up to `max_attempts` (3). Then `extract` raises `ExtractionError`.

### Planning

`/plan <request>` splits the request into steps before doing anything, shows the plan, runs it only if the user approves it, and revises the steps left after each step:

```
START ──► plan ──► review_plan ──(declined)──► END
                       │ (approved)
                       ▼
                   start_step ──► execute_step ──► replan ──(answer)──► END
                       ▲                             │
                       └──────(steps left)───────────┘
```

| Node | Role |
|---|---|
| `plan` | Asks for a `Plan` with `extract`: the model sees the conversation and the list of tools, but cannot call them. At most 5 steps |
| `review_plan` | Pauses with `interrupt(plan)`, then goes to the first step or to the end with `Command(goto=...)` |
| `start_step` | Only announces the step in the stream (`StepStarted`). It is a node of its own because `execute_step` runs again after a tool approval |
| `execute_step` | Runs the step with the agent's graph, as a subgraph. The step's prompt carries the goal and what the steps done found, never the messages of the other steps |
| `replan` | Asks for a `Replan`: the final answer, or the steps left. With the answer, the request and the answer go into the chat's conversation |

`PlanRunner.run_stream`, `approve_plan_stream` and `resume_stream` yield the plan's events: `StepStarted`, `StepResult`, `PlanRevised` when the replanner changes the steps left, the agent's `ModelCalled`, `ToolRequested` and `ToolDone`, then a `PlanReview`, an `ApprovalRequest` or the `Reply`. `run`, `approve_plan` and `resume` read the same streams to their end.

A real run, with `/trace`, of the request the framework-free project measured: the time in Tokyo and in Bafoussam, the minutes left before midnight in each city, and a note.

![A plan of four steps: the times, the calculations and the note, with the approval of write_note in step 4](docs/images/plan-trace.png)

After the approval of `write_note`, the resumed stream counts from `#1` again. Calls `#3`, `#6`, `#9`, then `#2` after the approval, are the replans: none changed the steps, so there is no `[plan revised]` line. The same request without `/plan`, after `/reset`:

![The same request without a plan: both times in one call, both calculations in another, then the note](docs/images/no-plan-trace.png)

| December 2026, `gemini-3.5-flash-lite` | Model calls | Tokens in | Tokens out |
|---|---|---|---|
| With `/plan` | 13: the plan, 8 for the steps, 4 replans | 7,252 | 895 |
| Without a plan | 4 | 2,848 | 291 |

The framework-free project measured 11 calls and 13,538 tokens in with a plan, 4 calls and 2,908 tokens without: a plan cost 4.7 times the input tokens, against 2.5 times here. This version makes **more** calls, one replan after each step, but sends **fewer** tokens: there, each step was a turn of the chat, whose history grew and whose message repeated the whole plan. Here, each step starts from scratch: its calls stay between 580 and 920 tokens in, most of them the system prompt and the tools.

The conclusion of the framework-free project stands: without a plan, the model asked for both times in a single call, then for both calculations in a single call. Today's models already plan in their tool loop. An explicit plan pays off when it brings something the loop does not: a review before the agent acts, a long task where the model could lose its way, or a revision when a step finds something unexpected. Here, the 4 replans revised nothing: it is the price of being able to.

### Evaluation

The tests check the mechanics of the agent with a fake model; they cannot say whether Gemini picks the right tool, or whether a plan is padded. `agent-eval` runs a set of cases with the real model, several times each, since a model does not answer twice the same:

```
eval/cases.toml ──► for each case, N runs ──► run_case: the real agent, a fixed clock,
                                               every plan and tool call approved
                                         ──► grade: checks by code
                                         ──► judge_plan: a model judges the plan
                    ──► summarize: a pass rate per check, the failures, the errors, the mean cost
──► eval/results.md, dated, with the model
```

| Check | How |
|---|---|
| `answer contains '23:10' or '23h10'` | Code: an expected text, or one of its forms, is in the answer |
| `calls get_current_time(timezone='Asia/Tokyo')` | Code: the call is in the trajectory, with at least these arguments, in any order. An extra call is not a fault |
| `plan has at most 1 step(s)` | Code: the plan as proposed, before any revision, has no more steps than needed |
| `judge: every step of the plan is useful` | A model, on an agent of its own that sees the tools but cannot call them, says for each step whether the request needs it, and why |

- **A fixed clock**: `get_current_time` reads a clock the caller gives (`build_tools(notes_dir, now)`). The evaluation fixes it on 2 December 2026 at 14:10 UTC, so "23:10 in Tokyo" and "50 minutes before midnight" are known in advance.
- **Readable failures**: a failed check shows what explains it, with the run it happened on: the answer given, the calls made, the steps of the plan, or the reasons of the judge.
- **Errors apart**: a run that raises, such as an API outage, is not a fault of the agent. It is listed under `Errors:`, and the rates count the runs that ended.
- **A checked judge**: `agent-eval --judge` has the judge judge 8 plans written by hand, half with a useless step, and compares with the verdict of a person. A first prompt made it reject every step that wrote a note or used the calculator, mistaking them for "writing the final answer"; once fixed, and given the tools, it agreed 24 times out of 24 (3 judgements per plan, December 2026).

The first evaluation found a fault the trials had only glimpsed: **the replanner ended plans too early**. Its prompt said to give the answer "if the steps done are enough": it skipped the calculation and computed by heart, or skipped the note the user asked for, while still giving the right figures. The fix, a prompt and a field description that keep the steps left, was measured on the same cases (`gemini-3.5-flash-lite`, 5 runs each):

| Check | Baseline (4 Dec.) | Replanner fixed (7 Dec.) | Answer fixed (7 Dec.) |
|---|---|---|---|
| `calls calculate()` in `plan-midnight-tokyo` | 2/5 | 5/5 | |
| `calls write_note()` in `plan-midnight-two-cities` | 2/4 | 5/5 | 4/4 |
| The figures in that answer | 4/4 | 4/5 | 4/4 |
| Mean cost of `plan-midnight-tokyo` | 5.2 calls, 2,207 tokens in | 7.0 calls, 3,172 tokens in | |
| Mean cost of `plan-midnight-two-cities` | 10.2 calls, 5,771 tokens in | 11.8 calls, 6,918 tokens in | 13.0 calls, 7,771 tokens in |

The fix had a side effect: once the note ran, the replanner sometimes answered "the results were saved in a note", without them. A second sentence fixed it. The steps that now run cost 20 to 45 % more input tokens: the price of a calculator and a note that are no longer skipped. The criteria were set before each change, and each report is committed in `eval/`: `results.md` for the baseline, `after.md` and `after-two-cities.md` for the first fix, `after-answer.md` for the second. A run short of 5 is an API error.

### Commands

| Command | Action |
|---|---|
| `/history` | Show the conversation, one line per message, with the tool calls the model asked for |
| `/reset` | Start a new conversation |
| `/trace` | Show or hide the model calls, their tokens and the tool calls |
| `/tasks` | List the tasks mentioned in the conversation, the most urgent first |
| `/plan <request>` | Plan the request, ask for approval, then run it step by step, revising the steps left |
| `/quit`, `/exit`, `Ctrl+D` | Leave |
| `Ctrl+C` | Cancel the current request or approval question, or leave at the prompt |

Each command is a method of `ChatCli`, found in a dictionary: adding a command adds a method and a line, without touching the chat loop. `/plan` is the exception: it takes the rest of the line as its request.

## Getting started

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/) and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/azeupaul/agent-ia-langgraph.git
cd agent-ia-langgraph
uv sync
cp .env.example .env   # then set your API key in .env
uv run agent-ia-langgraph
```

| Variable | Required | Default |
|---|---|---|
| `GEMINI_API_KEY` | yes | |
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` |
| `MAX_HISTORY_TOKENS` | no | unset: never summarize. The tokens the old turns may reach before they are summarized |
| `LANGGRAPH_STRICT_MSGPACK` | no | unset: LangGraph warns when it reads back the plan's types. Set it to `true` in the shell, not in `.env`: `LANGGRAPH_STRICT_MSGPACK=true uv run agent-ia-langgraph` |

`langchain-google-genai` reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) itself, so the `.env` file of the framework-free project works as is. Without a key, the chat refuses to start. An invalid key only fails at the first request.

To run the evaluation, which calls Gemini and costs requests:

```bash
LANGGRAPH_STRICT_MSGPACK=true uv run agent-eval --runs 5                 # every case: eval/results.md
LANGGRAPH_STRICT_MSGPACK=true uv run agent-eval --only plan-note --runs 5 # some cases only
LANGGRAPH_STRICT_MSGPACK=true uv run agent-eval --judge --runs 3         # check the judge: eval/judge_check.md
```

## Development

```bash
uv run pytest                     # run the tests
uv run pre-commit install         # once: run the checks before each commit
uv run pre-commit run --all-files # run them manually
```

The checks are `ruff format`, `ruff check`, `mypy` in strict mode and `pytest`. GitHub Actions runs the same hooks on every push and pull request. `pre-commit run --all-files` only checks the files git tracks: add new files with `git add` first.

The code is a package in `src/agent_ia_langgraph/`, installed in editable mode by `uv sync`, so the tests import it like any other package.

The tests never call Gemini. They go through the real graph and checkpointer, and replace only the chat model, the one external boundary, with `RecordingChatModel` (`tests/fakes.py`). It replays scripted replies, streams them word by word with their tool calls and token counts, records what the agent sends, can fail like an API error or a `Ctrl+C`, on one call or from one on, and answers `with_structured_output` like Gemini's JSON mode.

## Roadmap

Each step maps a mechanism written by hand in the framework-free project to its LangGraph equivalent.

- [x] 0. Setup: uv, `langgraph`, `langchain-google-genai`, quality checks, and a fake chat model for the tests (`RecordingChatModel`), built from the start instead of at the end
- [x] 1. Minimal graph: message state, a model node, an in-memory checkpointer and a thread
- [x] 2. Tools: LangChain tools, a tool node and a conditional edge, recursion limit
- [x] 3. Human in the loop: confirm `write_note` by interrupting the graph and resuming it
- [x] 4. Streaming and tracing
- [x] 5. Context management: trimming and summarizing messages
- [x] 6. Structured output with Pydantic
- [x] 7. Planning with replanning (plan-and-execute)
- [ ] Beyond the framework-free project
  - [x] Evaluation: a question set, LLM as a judge, before/after comparisons
  - [ ] RAG: long-term memory over the notes written by `write_note`
  - [ ] Multi-agents: a supervisor delegating to specialized agents
  - [ ] MCP: plugging in standardized external tools

Some known limitations of the framework-free project were left on purpose, to be solved here the framework's way: the model requesting a declined call again (step 3), a summary on every turn when the threshold is too low (step 5), and a plan that is never revised, whose step messages were stored as user messages (step 7).

## Known limitations

- The conversation lives in memory: it is lost when the chat ends. A persistent checkpointer, such as SQLite, would keep it.
- `/reset` does not free memory: every previous conversation stays in the checkpointer until the chat ends.
- With up to 6 attempts by default, a failing API can take a while before the error shows.
- `langchain-google-genai` only turns the **first** `SystemMessage` into `system_instruction`: a system message placed later, with none before it, is silently dropped. The agent always puts it first, and a test checks it.
- A model call's trace line comes after its text: LangGraph sends a node's update once the node has ended.
- The trace numbers the model calls per stream: after an approval, the resumed part counts from 1 again.
- The trace does not show how long a tool took. LangGraph's `tasks` stream mode would give it.
- `MAX_HISTORY_TOKENS` counts tokens approximately: it is a budget, not an exact limit. Below the size of one turn, the oldest turn is summarized at the start of nearly every turn, which is the point of such a threshold.
- A summary loses details: it keeps what the model judges useful.
- The trace of the chat does not show the extraction of `/tasks` or its invalid replies: `extract` runs outside the agent's graph and its stream. The trace of `/plan` does show the calls of the plan and the replans.
- The system prompt asks to use tools for "information you do not have": in a real run, the model called `get_current_time` after "I live in Bafoussam". The prompt could be tightened.
- Cancelling a turn removes its messages, not what its tools did: a note approved before a failure stays on disk, and the model does not know about it.
- The framework-free project saw the model ask again for a declined call. With Gemini 3 and the same refusal message, a first trial did not show it, but a model is not deterministic: it is not proven gone.
- The notes folder is relative to the folder the chat is started from.
- A plan lives in memory, like the conversation. `Ctrl+C` during a plan drops it: the next `/plan` starts a new one, and the steps already done are not resumed.
- The replanner used to answer as soon as it judged the results enough, skipping the steps left: the evaluation measured it, and its prompt was fixed (see [Evaluation](#evaluation)). A model is not deterministic: the fix lowers the rate, measured on 5 runs, it does not prove the fault gone.
- The planner sometimes adds a last step such as "Write the final answer", which the replanner does anyway: once in 5 runs of `plan-time-tokyo`, on 7 December. The replanner dropped it, and the judge caught it.
- An evaluation measures one model, `gemini-3.5-flash-lite`, on 10 cases and 5 runs: rates of a few runs, not statistics. The free tier of the Gemini API allows 500 requests a day, and a whole evaluation takes about 220: `--only` runs a few cases. The API sometimes answers `503 UNAVAILABLE`: such runs are reported as errors, apart from the rates.
- The judge agreed with a person on 24 of 24 judgements, but on 8 plans written by hand, clear-cut, and judged by the same model as the agent's.
- The checks of the answers compare exact texts: an expected text must list its forms, such as "23:10" and "23h10". No check can say that a tool must *not* be called.
- Without `LANGGRAPH_STRICT_MSGPACK=true`, the chat prints LangGraph's warnings about the plan's types it reads back from the checkpoint. The variable must be set before LangGraph is imported, so the `.env` file is read too late for it.

## License

[MIT](LICENSE)
