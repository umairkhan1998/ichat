import re
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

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


# Search function for fetching HS6 and UK codes from the database.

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


# Quick mode 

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
    """Yield the reply in steps, so the heading shows before the top matches are ready."""
    heading = get_heading(query)
    if not heading:
        yield "I couldn't find an HS heading for that. Try describing the product in more detail."
        return

    yield f"Heading: {heading}\n\n"

    # Collect every UK code under the heading: code -> description
    uk_codes = {}
    for row in search_hs6(heading):
        for uk in search_uk(f"{row['hs_code']:06d}"):
            uk_codes[f"{uk['hs_code']:010d}"] = uk["description"]

    if not uk_codes:
        yield "No UK codes found under this heading."
        return

    if len(uk_codes) <= TOP_N:
        top = list(uk_codes)
    else:
        top = pick_top_codes(query, uk_codes) or list(uk_codes)[:TOP_N]

    lines = ["Top matches:"]
    for number, code in enumerate(top, 1):
        lines.append(f"{number}. {code} - {uk_codes[code]}")
    yield "\n".join(lines)


# Deep think

@tool("search_hs6")
def search_hs6_tool(heading: str) -> str:
    """Get all 6-digit HS codes and descriptions under a 4-digit HS heading, e.g. 6109 or 0101."""
    print(f"  [searching search_hs6 {heading}]")
    lines = [f"{row['hs_code']:06d} - {row['description']}" for row in search_hs6(heading)]
    return "\n".join(lines) or "No codes found."


@tool("search_uk")
def search_uk_tool(hs6_code: str) -> str:
    """Get all 10-digit UK commodity codes and descriptions under a 6-digit HS code, e.g. 610910."""
    print(f"  [searching search_uk {hs6_code}]")
    lines = [f"{row['hs_code']:010d} - {row['description']}" for row in search_uk(hs6_code)]
    return "\n".join(lines) or "No codes found."


tools = [search_hs6_tool, search_uk_tool]
model = ChatAnthropic(model=MODEL, max_tokens=16000,streaming=True).bind_tools(tools)


def agent_node(state: MessagesState):
    response = model.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
    if response.response_metadata.get("stop_reason") == "refusal":
        raise RuntimeError("Claude can't help with that request.")
    return {"messages": [response]}

# compiling the graph with the agent and tools
builder = StateGraph(MessagesState)   # creates the workflow, messsages defined as the state of the graph.
builder.add_node("agent", agent_node) # create node called agent.
builder.add_node("tools", ToolNode(tools, handle_tool_errors=True)) # create node responsble for handling tools.
builder.add_edge(START, "agent") # start -> agent
builder.add_conditional_edges("agent", tools_condition)  # tool call -> "tools", answer -> end
builder.add_edge("tools", "agent")
graph = builder.compile()


def ask_claude(messages):
    """Yield the reply text piece by piece as Claude writes it."""
    final_state = None
    try:
        for mode, data in graph.stream(
            {"messages": messages},
            {"recursion_limit": 2 * MAX_TOOL_CALLS + 1},
            stream_mode=["messages", "values"],
        ):
            if mode == "messages":
                chunk, metadata = data
                if metadata["langgraph_node"] == "agent" and chunk.text:
                    yield chunk.text
            else:
                final_state = data
    except GraphRecursionError:
        raise RuntimeError("Too many searches without an answer. Try adding more details.")

    messages[:] = final_state["messages"]
# def ask_claude(messages):
#     try:
#         # Each search is 2 steps (agent + tools), plus 1 for the final answer
#         result = graph.invoke({"messages": messages}, {"recursion_limit": 2 * MAX_TOOL_CALLS + 1})
#     except GraphRecursionError:
#         raise RuntimeError("Too many searches without an answer. Try adding more details.")

#     messages[:] = result["messages"]
#     return result["messages"][-1].text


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
