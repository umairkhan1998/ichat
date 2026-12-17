import re
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from psycopg import sql

from client import client, MODEL
from db import fetch_all

MAX_TOOL_CALLS = 10
TOP_N = 2

# Every country table in the tariff schema: table name -> (country name, digits in its codes)
COUNTRIES = {
    "ae": ("United Arab Emirates", 12),
    "ag": ("Antigua and Barbuda", 8),
    "ar": ("Argentina", 8),
    "au": ("Australia", 8),
    "bb": ("Barbados", 11),
    "bd": ("Bangladesh", 8),
    "bj": ("Benin", 10),
    "bn": ("Brunei", 8),
    "br": ("Brazil", 8),
    "bs": ("Bahamas", 8),
    "bt": ("Bhutan", 8),
    "ca": ("Canada", 10),
    "ch": ("Switzerland", 8),
    "ci": ("Ivory Coast", 10),
    "cl": ("Chile", 8),
    "cn": ("China", 8),
    "co": ("Colombia", 10),
    "cr": ("Costa Rica", 10),
    "dm": ("Dominica", 8),
    "eu": ("European Union", 10),
    "gd": ("Grenada", 8),
    "hk": ("Hong Kong", 8),
    "ht": ("Haiti", 8),
    "ind": ("India", 8),
    "jm": ("Jamaica", 10),
    "jp": ("Japan", 9),
    "ke": ("Kenya", 8),
    "kn": ("Saint Kitts and Nevis", 8),
    "kr": ("South Korea", 10),
    "kz": ("Kazakhstan", 10),
    "lc": ("Saint Lucia", 8),
    "lk": ("Sri Lanka", 8),
    "ma": ("Morocco", 10),
    "mu": ("Mauritius", 8),
    "mx": ("Mexico", 8),
    "my": ("Malaysia", 10),
    "ng": ("Nigeria", 10),
    "no": ("Norway", 8),
    "om": ("Oman", 12),
    "pk": ("Pakistan", 8),
    "pry": ("Paraguay", 8),
    "qa": ("Qatar", 12),
    "rs": ("Serbia", 10),
    "ru": ("Russia", 10),
    "rw": ("Rwanda", 8),
    "sa": ("Saudi Arabia", 12),
    "sg": ("Singapore", 8),
    "shj": ("Sharjah", 8),
    "sn": ("Senegal", 10),
    "tw": ("Taiwan", 10),
    "tz": ("Tanzania", 8),
    "ua": ("Ukraine", 10),
    "ug": ("Uganda", 8),
    "uk": ("United Kingdom", 10),
    "us": ("United States", 10),
    "uy": ("Uruguay", 10),
    "vc": ("Saint Vincent and the Grenadines", 8),
    "vn": ("Vietnam", 8),
}
DEFAULT_COUNTRY = "uk"
COUNTRY_LIST = "\n".join(f"{code} = {name}" for code, (name, _) in COUNTRIES.items())

QUICK_PROMPT = (
    "You are a customs classification assistant. "
    "Given a product description, reply with its 4-digit HS heading code and a country code, "
    "separated by a space (for example: 6109 uk). "
    "Use the country the user names, even if it is short or misspelled (pk, pak and paakistan all mean pk). "
    f"If the user names no country, use {DEFAULT_COUNTRY}. "
    "If the user names a country that is not in the list, use none (for example: 8302 none). "
    "Do not add any other text.\n\n"
    f"Country codes:\n{COUNTRY_LIST}"
)
TOP_CODES_PROMPT = (
    "You are a customs classification assistant. "
    f"From the list of tariff codes, pick the {TOP_N} that best match the product, best match first. "
    "Reply with only the codes, one per line. Do not add any other text."
)

BEST_MATCH_PROMPT = (
    "You are a customs classification assistant. "
    "From the numbered tariff codes, choose the one that best matches the product. "
    "Reply in exactly this format:\n"
    "Best: <the code>\n"
    "Reason: <one or two sentences on why it fits the product better than the other codes>"
)

SYSTEM_PROMPT = f"""You are a customs classification assistant.
Find the correct national tariff code for the product the user describes.

Country:
- Use the country the user names, even if it is short or misspelled
  (for example pk, pak and paakistan all mean Pakistan).
- If the user names no country, keep the country from earlier in the conversation,
  or use {DEFAULT_COUNTRY} if there is none.
- If the user asks for a country that is not in the list below, say it is not supported yet.

How to work:
1. Pick the most likely 4-digit HS heading and call search_hs6 to see its 6-digit codes.
2. Call search_national with the country code and the best 6-digit code to see that country's codes.
3. If the results don't fit the product, try another heading.

Rules:
- Only give codes that came back from the tools. Never make up a code.
- If a detail that changes the code is missing (for example material, use, or who it is for),
  ask the user one short question instead of guessing.
- If the message is not about a product, say you can only help classify products.

When you have the answer, reply in this format:
Country: <country name>
Code: <national code>
Description: <description>
Reason: <one or two sentences>

Supported countries (code = name):
{COUNTRY_LIST}"""


# Search functions for fetching HS6 and national codes from the database.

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


def search_national(country, hs6_code):
    if country not in COUNTRIES:
        raise ValueError(f"Unknown country code: {country}")
    if not (hs6_code.isdigit() and len(hs6_code) == 6):
        raise ValueError("hs6_code must be exactly 6 digits")

    # With 10-digit codes, 610910 matches 6109100000 to 6109109999
    width = 10 ** (COUNTRIES[country][1] - 6)
    start = int(hs6_code) * width
    query = sql.SQL(
        "SELECT hs_code, description FROM tariff.{} "
        "WHERE hs_code BETWEEN %s AND %s ORDER BY hs_code"
    ).format(sql.Identifier(country))
    return fetch_all(query, (start, start + width - 1))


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
        return None, DEFAULT_COUNTRY

    # Reply looks like "8302 pk"
    reply = "".join(b.text for b in response.content if b.type == "text").lower()
    match = re.search(r"\b(\d{4})\b\s*([a-z]*)", reply)
    if not match:
        return None, DEFAULT_COUNTRY

    heading, country = match.groups()
    if not country:
        return heading, DEFAULT_COUNTRY
    # "none" or any code we don't have means the country isn't supported
    return heading, country if country in COUNTRIES else None


def pick_top_codes(query, codes, digits):
    code_list = "\n".join(f"{code} - {description}" for code, description in codes.items())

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
    for code in re.findall(rf"\b\d{{{digits}}}\b", reply):
        if code in codes and code not in top:
            top.append(code)
    return top[:TOP_N]


def pick_best_match(query, top, codes):
    """Ask Claude which of the top codes fits best. Returns (code, reason), or (None, None)."""
    code_list = "\n".join(f"{code} - {codes[code]}" for code in top)

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=BEST_MATCH_PROMPT,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": f"Product: {query}\n\nCodes:\n{code_list}"}],
    )
    reply = "".join(b.text for b in response.content if b.type == "text")

    # Only accept a code that is really one of the top matches
    best = re.search(r"Best:\s*(\d+)", reply)
    reason = re.search(r"Reason:\s*(.+)", reply, re.DOTALL)
    if not best or best.group(1) not in top or not reason:
        return None, None
    return best.group(1), reason.group(1).strip()


def quick_search(query):
    """Yield the reply in steps, so the heading shows before the top matches are ready."""
    heading, country = get_heading(query)
    if not heading:
        yield "I couldn't find an HS heading for that. Try describing the product in more detail."
        return
    if not country:
        yield "Sorry, that country isn't in our tariff data yet. Try another country, or leave the country out to get UK codes."
        return

    name, digits = COUNTRIES[country]
    yield f"Country: {name}\nHeading: {heading}\n\n"

    # Collect every national code under the heading: code -> description
    codes = {}
    for row in search_hs6(heading):
        for national in search_national(country, f"{row['hs_code']:06d}"):
            codes[f"{national['hs_code']:0{digits}d}"] = national["description"]

    if not codes:
        yield f"No {name} codes found under this heading."
        return

    if len(codes) <= TOP_N:
        top = list(codes)
    else:
        top = pick_top_codes(query, codes, digits) or list(codes)[:TOP_N]

    lines = ["Top matches:"]
    for number, code in enumerate(top, 1):
        lines.append(f"{number}. {code} - {codes[code]}")
    yield "\n".join(lines)

    best, reason = pick_best_match(query, top, codes)
    if best:
        yield f"\n\nBest match: {best} - {codes[best]}\nWhy: {reason}"


# Deep think

@tool("search_hs6")
def search_hs6_tool(heading: str) -> str:
    """Get all 6-digit HS codes and descriptions under a 4-digit HS heading, e.g. 6109 or 0101."""
    print(f"  [searching search_hs6 {heading}]")
    lines = [f"{row['hs_code']:06d} - {row['description']}" for row in search_hs6(heading)]
    return "\n".join(lines) or "No codes found."


@tool("search_national")
def search_national_tool(country: str, hs6_code: str) -> str:
    """Get all national tariff codes and descriptions for one country under a 6-digit HS code.
    country is a code from the supported list, e.g. uk, pk or us. hs6_code is e.g. 610910."""
    print(f"  [searching search_national {country} {hs6_code}]")
    rows = search_national(country, hs6_code)
    digits = COUNTRIES[country][1]
    lines = [f"{row['hs_code']:0{digits}d} - {row['description']}" for row in rows]
    return "\n".join(lines) or "No codes found."


tools = [search_hs6_tool, search_national_tool]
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
