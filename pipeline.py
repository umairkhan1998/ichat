from client import client, MODEL
from db import fetch_all

MAX_TOOL_CALLS = 10

SYSTEM_PROMPT = """You are a UK customs classification assistant.
Find the correct 10-digit UK commodity code for the product the user describes.

How to work:
1. Pick the most likely 4-digit HS heading and call search_hs6 to see its 6-digit codes.
2. Call search_uk with the best 6-digit code to see the 10-digit UK codes.
3. If the results don't fit the product, try another heading.

Rules:
- Only give codes that came back from the tools. Never make up a code.
- If a detail that changes the code is missing (for example material, use, or who it is for),
  ask the user one short question instead of guessing.
- If the message is not about a product, say you can only help classify products.

When you have the answer, reply in this format:
Code: <10-digit code>
Description: <UK description>
Reason: <one or two sentences>"""

TOOLS = [
    {
        "name": "search_hs6",
        "description": "Get all 6-digit HS codes and descriptions under a 4-digit HS heading.",
        "input_schema": {
            "type": "object",
            "properties": {
                "heading": {"type": "string", "description": "4-digit HS heading, e.g. 6109 or 0101"},
            },
            "required": ["heading"],
        },
    },
    {
        "name": "search_uk",
        "description": "Get all 10-digit UK commodity codes and descriptions under a 6-digit HS code.",
        "input_schema": {
            "type": "object",
            "properties": {
                "hs6_code": {"type": "string", "description": "6-digit HS code, e.g. 610910"},
            },
            "required": ["hs6_code"],
        },
    },
]


def search_hs6(heading):
    if not (heading.isdigit() and len(heading) == 4):
        raise ValueError("heading must be exactly 4 digits")

    # hs_code is a bigint, so 6109 matches 610900 to 610999
    start = int(heading) * 100
    return fetch_all(
        "SELECT DISTINCT hs_code, description FROM tariff.hs6 "
        "WHERE hs_code BETWEEN %s AND %s ORDER BY hs_code",
        (start, start + 99),
    )


def search_uk(hs6_code):
    if not (hs6_code.isdigit() and len(hs6_code) == 6):
        raise ValueError("hs6_code must be exactly 6 digits")

    # UK codes are 10 digits, so 610910 matches 6109100000 to 6109109999
    start = int(hs6_code) * 10000
    return fetch_all(
        "SELECT hs_code, description FROM tariff.uk "
        "WHERE hs_code BETWEEN %s AND %s ORDER BY hs_code",
        (start, start + 9999),
    )


def run_tool(name, tool_input):
    if name == "search_hs6":
        rows = search_hs6(tool_input["heading"])
        lines = [f"{row['hs_code']:06d} - {row['description']}" for row in rows]
    elif name == "search_uk":
        rows = search_uk(tool_input["hs6_code"])
        lines = [f"{row['hs_code']:010d} - {row['description']}" for row in rows]
    else:
        raise ValueError(f"Unknown tool: {name}")

    if not lines:
        return "No codes found."
    return "\n".join(lines)


def ask_claude(messages):
    for _ in range(MAX_TOOL_CALLS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason == "refusal":
            raise RuntimeError("Claude can't help with that request.")

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            print(f"  [searching {block.name} {block.input}]")
            try:
                result = run_tool(block.name, block.input)
                is_error = False
            except Exception as e:
                result = f"Error: {e}"
                is_error = True

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result,
                "is_error": is_error,
            })

        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError("Too many searches without an answer. Try adding more details.")


def main():
    messages = []
    print("Describe a product to classify. Type 'q' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() == "q":
            break
        if not query:
            continue

        start = len(messages)
        messages.append({"role": "user", "content": query})

        try:
            print(f"Claude: {ask_claude(messages)}\n")
        except Exception as e:
            # Remove this failed turn so the conversation stays valid
            del messages[start:]
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
