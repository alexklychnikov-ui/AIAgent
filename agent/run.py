import os
import sys

from .agent import build_agent, run_agent_query


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    print("Локальный AI-агент запущен. Введите 'exit' или 'quit' для выхода.")
    try:
        agent = build_agent()
    except Exception as e:
        print(f"Ошибка инициализации агента: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("\n>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Пока!")
            break

        if not user_input:
            continue

        try:
            response = run_agent_query(agent, user_input)
        except Exception as e:
            print(f"Ошибка при обработке запроса: {e}")
            continue

        print("\n=== Ответ агента ===")
        print(response)


if __name__ == "__main__":
    # Позволяет запускать как `python -m agent.run` или напрямую из корня: `python -m agent.run`
    main()

