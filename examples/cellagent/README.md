# CellAgent

CellAgent demonstrates how to orchestrate multiple LLM-powered expert roles to
perform single-cell RNA sequencing (scRNA-seq) data analysis.  The framework is
built on top of [LangGraph](https://github.com/langchain-ai/langgraph) and
implements a hierarchical, self-optimising workflow:

- **Planner** – decomposes a user request into an ordered list of subtasks.
- **Executor** – itself composed of a *Tool Selector* and *Code Programmer*.
  It chooses which registered tools to use for a step and then generates Python
  code that calls those tools.  Local memory tracks multiple attempts for the
  current step while global memory stores the final code for previous steps.
- **Evaluator** – inspects the produced code and either approves it or requests
  another attempt.  Approved code is appended to the global memory so later
  steps can build upon earlier results.

Tools are registered programmatically via a `ToolRegistry`.  The example ships
with a few placeholder functions (`quality_control`, `normalize`,
`find_hvgs`) but any callable with a docstring can be added.

The agents communicate through a shared `AgentState` and are composed into a
`StateGraph`.  The resulting graph can process natural language instructions and
iteratively refine its outputs without human supervision, enabling automated
scRNA-seq analyses such as preprocessing, batch correction and cell type
annotation.

See [`cellagent.py`](./cellagent.py) for the implementation details.
