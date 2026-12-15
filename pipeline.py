import re

from client import client, MODEL
from db import fetch_all

MAX_TOOL_CALLS = 10
TOP_N = 2  

QUICK_PROMPT = (
    "You are a customs classification assistant. "
    "Given a product description, reply with only its 4-digit HS heading code "
    "(for example: 6109). Do not add any other text."
)
TOP_CODES_PROMPT = (
    "You are a customs classification assistant. "
    f"From the list of UK commodity codes, pick the {TOP_N} that best match the product, best match first. "
    "Reply with only the 10-digit codes, one per line. Do not add any other text."
)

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


# ---------- Quick mode (deep think off) ----------

def get_heading(query):
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=QUICK_PROMPT,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": query}],
    )
    if response.stop_reason == "refusal":
        return None

    reply = "".join(b.text for b in response.content if b.type == "text")
    match = re.search(r"\b\d{4}\b", reply)
    return match.group() if match else None

def pick_top_codes(query, uk_codes):
    code_list = "\n".join(f"{code} - {description}" for code, description in uk_codes.items())

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=TOP_CODES_PROMPT,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": f"Product: {query}\n\nCodes:\n{code_list}"}],
    )
    reply = "".join(b.text for b in response.content if b.type == "text")

    # Keep only codes that are really in the list, in Claude's order, no duplicates
    top = []
    for code in re.findall(r"\b\d{10}\b", reply):
        if code in uk_codes and code not in top:
            top.append(code)
    return top[:TOP_N]


def quick_search(query):
    heading = get_heading(query)
    if not heading:
        return "I couldn't find an HS heading for that. Try describing the product in more detail."

    # Collect every UK code under the heading: code -> description
    uk_codes = {}
    for row in search_hs6(heading):
        for uk in search_uk(f"{row['hs_code']:06d}"):
            uk_codes[f"{uk['hs_code']:010d}"] = uk["description"]

    if not uk_codes:
        return f"Heading {heading}: no UK codes found."

    if len(uk_codes) <= TOP_N:
        top = list(uk_codes)
    else:
        top = pick_top_codes(query, uk_codes) or list(uk_codes)[:TOP_N]

    lines = ["Top matches:"]
    for number, code in enumerate(top, 1):
        lines.append(f"{number}. {code} - {uk_codes[code]}")
    return "\n".join(lines)

# def quick_search(query):
#     heading = get_heading(query)
#     if not heading:
#         return "I couldn't find an HS heading for that. Try describing the product in more detail."

#     hs6_rows = search_hs6(heading)
#     if not hs6_rows:
#         return f"Heading {heading}: no HS6 codes found."

#     lines = [f"Heading: {heading}"]
#     for row in hs6_rows:
#         hs6_code = f"{row['hs_code']:06d}"
#         lines.append(f"\nHS6 {hs6_code} - {row['description']}")

#         uk_rows = search_uk(hs6_code)
#         if not uk_rows:
#             lines.append("  No UK codes found.")
#         for uk in uk_rows:
#             lines.append(f"  {uk['hs_code']:010d} - {uk['description']}")

#     return "\n".join(lines)


# ---------- Deep think mode ----------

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
