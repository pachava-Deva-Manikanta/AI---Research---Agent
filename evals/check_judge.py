"""Tests the judge with planted mistakes. A judge that passes them is useless."""

import asyncio

from evals.metrics import judge

STATE = {
    "verified": [
        {"id": 1, "quote": "Redis keeps its data in memory, which makes reads fast."},
        {"id": 2, "quote": "PostgreSQL has built-in support for JSON data."},
    ],
    "report": {
        "sections": [
            {
                "claims": [
                    # correct
                    {"text": "Redis keeps data in memory.", "evidence_ids": [1]},
                    # exaggerated
                    {"text": "Redis is faster than every other database.", "evidence_ids": [1]},
                    # true, but cites the wrong quote
                    {"text": "PostgreSQL supports JSON data.", "evidence_ids": [1]},
                ]
            }
        ],
        "summary": "Redis was created by Google.",  # invented
    },
}
KEY_POINTS = [
    "Redis stores data in memory",  # in the report
    "Redis can copy data to replica servers",  # missing
]
EXPECTED = {"points_covered": 1, "claims_cited_correctly": 1, "unsupported": 2}


async def main() -> None:
    print("Judging... this waits about a minute for the rate limit.")
    result = await judge(KEY_POINTS, STATE)
    for name, expected in EXPECTED.items():
        mark = "PASS" if result[name] == expected else "FAIL"
        print(f"{mark}  {name}: expected {expected}, judge said {result[name]}")


if __name__ == "__main__":
    asyncio.run(main())