import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"


def chat(messages, user_input, system="You are a helpful assistant."):
    messages.append({"role": "user", "content": user_input})

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system,
            messages=messages,
        )
    except Exception:
        messages.pop()
        raise
    if response.stop_reason == "refusal":
        messages.pop()
        return "Sorry, I can't help with that."
    messages.append({"role": "assistant", "content": response.content})
    return "".join(b.text for b in response.content if b.type == "text")

def main():
    messages = []
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You   ee: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        try:
            print(f"Claude: {chat(messages, user_input)}\n")
        except anthropic.APIError as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()