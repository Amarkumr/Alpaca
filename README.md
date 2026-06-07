# Alpaca

Alpaca is an autonomous Python coding agent built with LangGraph and a local
Ollama chat model. You describe a task in natural language, and Alpaca plans
the work, writes Python code to disk, runs it, inspects stdout/stderr, and
iterates on failures until the script runs cleanly.

## Model

The agent is configured for the **minimax-m3:cloud** model:

`python
MODEL_NAME = "minimax-m3:cloud"
`

Pull or run the model with Ollama before launching Alpaca:

`powershell
ollama pull minimax-m3:cloud
`

The model name is consumed by ChatOllama(model=MODEL_NAME, temperature=0) in
uild_graph(). There is no other hard-coded reference to the previous
qwen2.5-coder:7b model.

## Tools

Alpaca exposes three tools to the model:

- write_file(path, content) - saves generated code or text.
- ead_file(path) - reads a file's contents for the model to inspect.
- execute_python_script(path) - runs a .py file and returns stdout,
  stderr, and the exit code.

## Safety: workspace boundary

Every tool routes file access through _safe_path, which:

- Resolves absolute paths directly, and joins relative paths to
  WORKSPACE_DIR = Path.cwd().resolve().
- Calls Path.relative_to(WORKSPACE_DIR) and raises ValueError if the
  resolved path escapes the workspace. The agent cannot read, write, or
  execute anything outside the directory it was launched from.
- execute_python_script additionally rejects anything whose Path.suffix
  is not exactly .py, so the model cannot trick the agent into running a
  .bat, .ps1, .exe, or other native script.

## Requirements

- Python 3.10+
- Ollama running locally with minimax-m3:cloud available
- Dependencies:

  `powershell
  pip install langchain-core langchain-ollama langgraph
  `

## Usage

`powershell
cd Alpaca
python main.py
`

Type a coding task at the Task>  prompt. Type exit, quit, or press
Ctrl+C to stop. The agent streams its tool calls and tool results so you
can follow along as it writes and runs code.
