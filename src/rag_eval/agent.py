"""M5 — LangGraph agent: Router -> Retriever -> Grader -> Generator.

Grader can retry retrieval up to 2 times if chunks look irrelevant.
Structured outputs via Pydantic at Router and Grader nodes.
"""
