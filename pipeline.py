import re

from client import chat
from db import fetch_all

SYSTEM_PROMPT = (
    "You are a customs classification assistant. "
    "Given a product description, reply with only its 4-digit HS heading code "
    "(for example: 6109). Do not add any other text."
)


def get_code(query):
    reply = chat([], query, system=SYSTEM_PROMPT)
    match = re.search(r"\b\d{4}\b", reply)
    if not match:
        raise ValueError(f"No 4-digit code in reply: {reply}")
    return match.group()


def search_hs6(code):
    # hs_code is a bigint, so 6109 matches 610900 to 610999
    start = int(code) * 100
    return fetch_all(
        "SELECT DISTINCT hs_code, description FROM tariff.hs6 "
        "WHERE hs_code BETWEEN %s AND %s ORDER BY hs_code",
        (start, start + 99),
    )


def search_uk(hs6_code):
    # UK codes are 10 digits, so 610910 matches 6109100000 to 6109109999
    start = int(hs6_code) * 10000
    return fetch_all(
        "SELECT hs_code, description FROM tariff.uk "
        "WHERE hs_code BETWEEN %s AND %s ORDER BY hs_code",
        (start, start + 9999),
    )


def main():
    print("Type 'q' to quit.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() == "q":
            break
        if not query:
            continue

        try:
            code = get_code(query)
            print(f"Code: {code}")

            rows = search_hs6(code)
            if not rows:
                print("No HS6 codes found.\n")
                continue

            for row in rows:
                print(f"\n  HS6 {row['hs_code']:06d}  {row['description']}")

                uk_rows = search_uk(row["hs_code"])
                if not uk_rows:
                    print("    No UK codes found.")

                for uk in uk_rows:
                    print(f"    UK {uk['hs_code']:010d}  {uk['description']}")
            print()
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
