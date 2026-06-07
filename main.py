import os
import sys
import subprocess
from pathlib import Path
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode, tools_condition


MODEL_NAME = "minimax-m3:cloud"
WORKSPACE_DIR = Path.cwd().resolve()
EXECUTION_TIMEOUT_SECONDS = 30


def _safe_path(filepath: str) -> Path:
    """
    Resolve a user-provided path safely inside the current workspace.
    This prevents accidental writes/reads/execution outside the project folder.
    """
    requested = Path(filepath)

    if requested.is_absolute():
        resolved = requested.resolve()
    else:
        resolved = (WORKSPACE_DIR / requested).resolve()

    try:
        resolved.relative_to(WORKSPACE_DIR)
    except ValueError as exc:
        raise ValueError(
            f"Access denied: '{filepath}' is outside the workspace '{WORKSPACE_DIR}'."
        ) from exc

    return resolved


@tool
def write_file(filepath: str, content: str) -> str:
    """
    Save generated code or text to a specified local file inside the workspace.
    Creates parent directories if needed.
    """
    try:
        path = _safe_path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} characters to {path}"
    except Exception as exc:
        return f"write_file error: {type(exc).__name__}: {exc}"


@tool
def read_file(filepath: str) -> str:
    """
    Read the content of a local file inside the workspace.
    """
    try:
        path = _safe_path(filepath)

        if not path.exists():
            return f"read_file error: file does not exist: {path}"

        if not path.is_file():
            return f"read_file error: path is not a file: {path}"

        return path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"read_file error: {type(exc).__name__}: {exc}"


@tool
def execute_python_script(filepath: str) -> str:
    """
    Execute a Python script using subprocess and return stdout, stderr, and exit code.
    """
    try:
        path = _safe_path(filepath)

        if not path.exists():
            return f"execute_python_script error: file does not exist: {path}"

        if path.suffix != ".py":
            return f"execute_python_script error: only .py files may be executed: {path}"

        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=EXECUTION_TIMEOUT_SECONDS,
        )

        stdout = result.stdout.strip() or "<empty>"
        stderr = result.stderr.strip() or "<empty>"

        return (
            f"Executed: {path}\n"
            f"Exit code: {result.returncode}\n\n"
            f"STDOUT:\n{stdout}\n\n"
            f"STDERR:\n{stderr}"
        )
    except subprocess.TimeoutExpired:
        return (
            f"execute_python_script error: execution timed out after "
            f"{EXECUTION_TIMEOUT_SECONDS} seconds"
        )
    except Exception as exc:
        return f"execute_python_script error: {type(exc).__name__}: {exc}"


TOOLS = [write_file, read_file, execute_python_script]


SYSTEM_PROMPT = f"""
You are an autonomous Python coding agent.

Your job:
1. Understand the user's coding request.
2. Write complete Python code to a local file.
3. Execute the Python file.
4. Inspect stdout, stderr, and exit code.
5. If there is an error or the result is wrong, read/edit the file and run it again.
6. Repeat until the solution works.
7. Only give a final response after the code has been saved and successfully tested.

Workspace:
{WORKSPACE_DIR}

Rules:
- Use tools to write files, read files, and execute Python scripts.
- Prefer simple, maintainable Python 3.10+ code.
- When writing code, include any needed imports.
- Do not claim success until execution succeeds.
- If a task is impossible, explain exactly why.
"""


def build_graph():
    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0,
    )

    llm_with_tools = llm.bind_tools(TOOLS)

    def agent_node(state: MessagesState) -> dict:
        """
        Agent node:
        Invokes the model with the current message history.
        The model may either produce a final answer or request one/more tool calls.
        """
        messages = state["messages"]

        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))

    graph.set_entry_point("agent")

    # Routing logic:
    # - If the latest AI message contains tool calls, route to the tools node.
    # - If there are no tool calls, the agent has produced its final answer, so end.
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    # After a tool runs, send the tool result back to the agent so it can inspect
    # output/errors and decide whether to revise, rerun, or finish.
    graph.add_edge("tools", "agent")

    return graph.compile()


def _print_message(message) -> None:
    if isinstance(message, AIMessage):
        if message.tool_calls:
            for call in message.tool_calls:
                name = call.get("name", "<unknown_tool>")
                args = call.get("args", {})
                print(f"\n[agent -> tool] {name}({args})")
        elif message.content:
            print(f"\n[agent]\n{message.content}")

    elif isinstance(message, ToolMessage):
        print(f"\n[tool result: {message.name}]\n{message.content}")

    elif isinstance(message, HumanMessage):
        print(f"\n[user]\n{message.content}")


def run_task(graph, task: str) -> None:
    initial_state = {
        "messages": [
            HumanMessage(content=task),
        ]
    }

    print("\n--- Agent started ---")

    for event in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in event.items():
            messages = node_output.get("messages", [])

            if not isinstance(messages, list):
                messages = [messages]

            for message in messages:
                _print_message(message)

    print("\n--- Agent finished ---")


def main() -> None:
    graph = build_graph()

    print("Autonomous Coding Agent")
    print(f"Model: {MODEL_NAME}")
    print(f"Workspace: {WORKSPACE_DIR}")
    print("Type 'exit', 'quit', or press Ctrl+C to stop.\n")

    while True:
        try:
            task = input("Task> ").strip()

            if not task:
                continue

            if task.lower() in {"exit", "quit"}:
                print("Goodbye.")
                break

            run_task(graph, task)

        except KeyboardInterrupt:
            print("\nGoodbye.")
            break
        except Exception as exc:
            print(f"\nRuntime error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()