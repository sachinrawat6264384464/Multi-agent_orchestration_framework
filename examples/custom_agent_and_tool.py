"""Example demonstrating custom BaseTool and custom BaseAgent registration."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field

from agentflow import AgentFlow
from agentflow.agents import AgentExecutionContext, AgentRole, BaseAgent
from agentflow.config import AgentFlowSettings
from agentflow.tools import BaseTool


class WordCountInput(BaseModel):
    text: str = Field(min_length=1)


class WordCountOutput(BaseModel):
    word_count: int


class WordCountTool(BaseTool[WordCountInput, WordCountOutput]):
    """Custom reusable tool counting words in text."""

    name = "word_count"
    description = "Count words in a text snippet."
    input_schema = WordCountInput
    output_schema = WordCountOutput
    allowed_roles = ("custom", "writer")

    async def run(self, validated_input: WordCountInput) -> WordCountOutput:
        return WordCountOutput(word_count=len(validated_input.text.split()))


class TechnicalWriterOutput(BaseModel):
    headline: str
    word_count: int
    body: str


class TechnicalWriterAgent(BaseAgent):
    """Custom specialized agent that uses the registered `word_count` tool."""

    name = "writer"
    role = AgentRole.CUSTOM
    description = "Produces concise technical documentation summaries."
    allowed_tools = ("word_count",)

    async def execute(self, context: AgentExecutionContext) -> BaseModel:
        draft = f"Technical brief for: {context.instruction}"
        count = 0
        if self._tool_runner is not None:
            tool_res = await self._tool_runner("word_count", {"text": draft}, self.name)
            count = int(tool_res["output"]["word_count"])
        return TechnicalWriterOutput(
            headline="AgentFlow Custom Agent Brief",
            word_count=count,
            body=draft,
        )


class _ScriptedLLM(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return "scripted-custom-demo"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.responses.pop(0))
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def main() -> None:
    model = _ScriptedLLM(
        responses=[
            json.dumps(
                {
                    "task_id": "custom_001",
                    "goal": "Draft a technical brief using custom writer agent",
                    "subtasks": [
                        {
                            "id": "write_1",
                            "description": "Summarize multi-agent architecture",
                            "assigned_agent": "writer",
                            "dependencies": [],
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "approved": True,
                    "score": 0.95,
                    "issues": [],
                    "feedback": "Concise and accurate.",
                    "requires_revision": False,
                }
            ),
        ]
    )

    framework = AgentFlow(model=model, settings=AgentFlowSettings(_env_file=None))
    framework.register_tool(WordCountTool())
    framework.register_agent(TechnicalWriterAgent())

    result = await framework.run("Create a brief about AgentFlow")
    print(json.dumps(result.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
