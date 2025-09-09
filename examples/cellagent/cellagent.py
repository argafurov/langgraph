from __future__ import annotations

"""CellAgent: LLM-driven multi-agent framework for scRNA-seq analysis.

This module showcases a miniature version of the architecture described in the
CellAgent paper.  It focuses on the *coordination* logic between a planning
agent, an executing agent (consisting of a tool selector and code programmer)
and an evaluator that decides whether to accept or retry a step.  The actual
biological analysis is delegated to tools that are registered with the
``ToolRegistry`` defined below.

The implementation emphasises three ideas:

* **Hierarchical decision making** – the ``Planner`` decomposes a user request
  into steps.  The ``Executor`` then handles each step by first choosing tools
  and subsequently generating code that calls those tools.
* **Self-iterative optimisation** – the ``Evaluator`` can request another
  attempt for a step, in which case the ``Executor`` sees the previous attempts
  in its local memory and can improve upon them.
* **Memory** – a light-weight ``Memory`` object keeps track of the final code
  for all completed steps (global memory) as well as intermediate attempts for
  the current step (local memory).  The global memory is fed back into the code
  programmer so later steps can build upon previous results.

The example is intentionally simple and does not execute the generated code.
Real deployments should execute the produced code in an isolated sandbox such as
``nbconvert`` and provide rich evaluation logic.
"""

from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# Tool registry


class ToolRegistry:
    """Simple registry of Python callables that the Executor may invoke."""

    def __init__(self) -> None:
        self._tools: Dict[str, Any] = {}

    def register(self, func: Any) -> Any:
        """Register ``func`` as an available tool."""

        self._tools[func.__name__] = func
        return func

    def names(self) -> List[str]:
        return list(self._tools)

    def docs(self, names: List[str] | None = None) -> Dict[str, str]:
        """Return docstrings for ``names`` or for all tools if ``None``."""

        selected = names or self.names()
        return {name: (self._tools[name].__doc__ or "") for name in selected}


tool_registry = ToolRegistry()


@tool_registry.register
def quality_control(data: Any) -> None:
    """Remove low quality cells and genes from ``data``."""


@tool_registry.register
def normalize(data: Any) -> None:
    """Normalise counts in ``data`` in-place."""


@tool_registry.register
def find_hvgs(data: Any) -> None:
    """Identify highly variable genes in ``data``."""


# ---------------------------------------------------------------------------
# Memory & State


@dataclass
class Memory:
    """Stores execution history for global and local scopes."""

    global_code: List[str] = field(default_factory=list)
    local_attempts: List[str] = field(default_factory=list)

    def reset_local(self) -> None:
        self.local_attempts.clear()


@dataclass
class AgentState:
    """Shared state passed between nodes of the CellAgent graph."""

    task: str
    data: str
    plan: List[str] = field(default_factory=list)
    step_index: int = 0
    result: Optional[str] = None
    tools: List[str] = field(default_factory=list)
    memory: Memory = field(default_factory=Memory)
    approved: bool = False


# ---------------------------------------------------------------------------
# Planner


class Planner:
    """Agent responsible for decomposing a task into ordered steps."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a planning expert for scRNA-seq data analysis. "
                    "Break the user request into a JSON array of ordered steps.",
                ),
                ("human", "Task: {task}\nData summary:\n{data}"),
            ]
        )

    def __call__(self, state: AgentState) -> AgentState:
        response = self.llm.invoke(self.prompt.format(task=state.task, data=state.data))
        plan = json.loads(response.content)
        state.plan = [str(step) for step in plan]
        state.step_index = 0
        state.memory.global_code.clear()
        return state


# ---------------------------------------------------------------------------
# Executor (Tool selector + Code programmer)


class ToolSelector:
    """LLM that selects relevant tools for a given instruction."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "From the following tools respond with a JSON array of tool "
                    "names that best match the user's step description.",
                ),
                (
                    "human",
                    "Step: {instruction}\nAvailable tools: {tool_info}\n",
                ),
            ]
        )

    def __call__(self, instruction: str) -> List[str]:
        tool_info = json.dumps(tool_registry.docs())
        response = self.llm.invoke(
            self.prompt.format(instruction=instruction, tool_info=tool_info)
        )
        try:
            return list(json.loads(response.content))
        except Exception:
            return []


class CodeProgrammer:
    """LLM that emits Python code for the current step."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert Python programmer with deep knowledge of "
                    "scRNA-seq analysis. Generate only executable Python code "
                    "that uses the provided tools.",
                ),
                (
                    "human",
                    "Step: {instruction}\nSelected tools: {docs}\nPrevious code:\n{history}\n",
                ),
            ]
        )

    def __call__(self, instruction: str, tools: List[str], memory: Memory) -> str:
        docs = json.dumps(tool_registry.docs(tools))
        history = "\n".join(memory.global_code)
        response = self.llm.invoke(
            self.prompt.format(instruction=instruction, docs=docs, history=history)
        )
        return response.content.strip()


class Executor:
    """Agent that generates and records code for a specific plan step."""

    def __init__(self, selector_llm: BaseChatModel, programmer_llm: BaseChatModel) -> None:
        self.selector = ToolSelector(selector_llm)
        self.programmer = CodeProgrammer(programmer_llm)

    def __call__(self, state: AgentState) -> AgentState:
        instruction = state.plan[state.step_index]
        # choose tools and generate code
        state.tools = self.selector(instruction)
        code = self.programmer(instruction, state.tools, state.memory)
        state.result = code
        state.memory.local_attempts.append(code)
        state.approved = False
        return state


# ---------------------------------------------------------------------------
# Evaluator


class Evaluator:
    """Agent that scores Executor output and decides on retries."""

    def __init__(self, llm: BaseChatModel, max_iterations: int = 1) -> None:
        self.llm = llm
        self.max_iterations = max_iterations
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a senior bioinformatician verifying scRNA-seq "
                    "analysis code. Respond with 'approve' to accept the "
                    "solution or 'retry' to request another attempt.",
                ),
                (
                    "human",
                    "Step: {instruction}\nCode:\n{code}\n",
                ),
            ]
        )

    def __call__(self, state: AgentState) -> AgentState:
        instruction = state.plan[state.step_index]
        verdict = self.llm.invoke(
            self.prompt.format(instruction=instruction, code=state.result)
        ).content.strip().lower()
        if verdict.startswith("approve"):
            state.memory.global_code.append(state.result or "")
            state.memory.reset_local()
            state.step_index += 1
            state.approved = True
        else:
            state.approved = False
        return state


# ---------------------------------------------------------------------------
# Wrapper


class CellAgent:
    """Convenience wrapper to build a CellAgent execution graph."""

    def __init__(
        self,
        planner_llm: BaseChatModel,
        selector_llm: BaseChatModel,
        programmer_llm: BaseChatModel,
        evaluator_llm: BaseChatModel,
    ) -> None:
        self.planner = Planner(planner_llm)
        self.executor = Executor(selector_llm, programmer_llm)
        self.evaluator = Evaluator(evaluator_llm)

    def build(self) -> Any:
        graph: StateGraph[AgentState] = StateGraph(AgentState)
        graph.add_node("plan", self.planner)
        graph.add_node("execute", self.executor)
        graph.add_node("evaluate", self.evaluator)
        graph.add_edge("plan", "execute")
        graph.add_edge("execute", "evaluate")
        graph.add_conditional_edges(
            "evaluate",
            lambda state: END
            if state.approved and state.step_index >= len(state.plan)
            else "execute",
        )
        graph.set_entry_point("plan")
        return graph.compile()

