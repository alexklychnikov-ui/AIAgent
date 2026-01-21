import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from .tools import append_memory_entry, get_langchain_tools


def build_agent() -> AgentExecutor:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Переменная окружения OPENAI_API_KEY не установлена. Укажи её в файле .env.")

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
    )

    tools = get_langchain_tools()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ты локальный русскоязычный ассистент. Отвечай кратко и по делу. "
                "Когда нужно, используй доступные инструменты.",
            ),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent_runnable = create_openai_tools_agent(
        llm=llm,
        tools=tools,
        prompt=prompt,
    )

    agent_executor = AgentExecutor(
        agent=agent_runnable,
        tools=tools,
        verbose=False,
    )

    return agent_executor


def run_agent_query(agent: AgentExecutor, user_input: str) -> str:
    result = agent.invoke({"input": user_input})
    if isinstance(result, dict) and "output" in result:
        output_text = str(result["output"])
    else:
        output_text = str(result)

    tool_usage: Dict[str, Any] = {}
    try:
        intermediate_steps = result.get("intermediate_steps") if isinstance(result, dict) else None
        if intermediate_steps:
            tool_usage = {
                "steps": [
                    {
                        "tool": str(step[0].tool),
                        "input": str(step[0].tool_input),
                        "output_preview": str(step[1])[:500],
                    }
                    for step in intermediate_steps
                ]
            }
    except Exception:
        tool_usage = {}

    append_memory_entry(user_input=user_input, agent_output=output_text, tool_usage=tool_usage)
    return output_text

