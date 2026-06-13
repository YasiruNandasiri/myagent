from dotenv import load_dotenv

load_dotenv()  # loads .env into os.environ before anything else

from agent import Agent, tool


@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    fake = {"colombo": "31°C and humid", "london": "14°C and drizzling", "new york": "22°C and sunny"}
    return fake.get(city.lower(), "Weather data unavailable.")


@tool
def reverse_string(text: str) -> str:
    """Reverse a string."""
    return text[::-1]


def main():
    agent = Agent(
        system_prompt="You are a helpful assistant. Use tools when needed to answer questions.",
        tools=[add_numbers, get_weather, reverse_string],
        max_iterations=6,
        verbose=True,
    )

    result = agent.run("What's the weather in London? Also, what is 42 plus 58?")
    print("\nFINAL ANSWER:", result)


if __name__ == "__main__":
    main()
