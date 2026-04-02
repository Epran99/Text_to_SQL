"""
Prompt templates for Text-to-SQL generation with SLMs.
Supports zero-shot, few-shot, and chain-of-thought strategies.
"""

from __future__ import annotations

from typing import Any


class PromptBuilder:
    """Builds prompts for Text-to-SQL tasks using various strategies."""

    # ------------------------------------------------------------------ #
    #  Zero-Shot
    # ------------------------------------------------------------------ #

    ZERO_SHOT_TEMPLATE = """Given the following database schema:

{schema}

Write a SQL query to answer the following question:
{question}

SQL:"""

    # ------------------------------------------------------------------ #
    #  Few-Shot
    # ------------------------------------------------------------------ #

    FEW_SHOT_TEMPLATE = """Given a database schema, write SQL queries to answer questions.

{examples}

Now, given the following schema:

{schema}

Question: {question}

SQL:"""

    FEW_SHOT_EXAMPLE_TEMPLATE = """Schema:
{schema}

Question: {question}
SQL: {sql}
"""

    # ------------------------------------------------------------------ #
    #  Chain-of-Thought
    # ------------------------------------------------------------------ #

    COT_TEMPLATE = """Given the following database schema:

{schema}

Question: {question}

Let's think step by step to write the SQL query:
1. Identify the relevant tables and columns.
2. Determine the necessary JOINs.
3. Apply any filters (WHERE clauses).
4. Add aggregations or sorting if needed.

Step-by-step reasoning:
{reasoning}

SQL:"""

    COT_ZERO_SHOT_TEMPLATE = """Given the following database schema:

{schema}

Question: {question}

Let's approach this step by step:
1. First, identify which tables contain the relevant data.
2. Determine how to join the tables if multiple are needed.
3. Figure out the filtering conditions.
4. Decide on any aggregations, grouping, or ordering.

Think through each step, then write the final SQL query.

SQL:"""

    # ------------------------------------------------------------------ #
    #  Builder Methods
    # ------------------------------------------------------------------ #

    def build_prompt(
        self,
        strategy: str,
        question: str,
        schema: str,
        examples: list[dict[str, Any]] | None = None,
        **kwargs,
    ) -> str:
        """Build a prompt using the specified strategy.

        Args:
            strategy: 'zero_shot', 'few_shot', or 'chain_of_thought'.
            question: The natural language question.
            schema: The database schema string.
            examples: Few-shot examples (for 'few_shot' strategy).

        Returns:
            Formatted prompt string.
        """
        if strategy == "zero_shot":
            return self._build_zero_shot(question, schema)
        elif strategy == "few_shot":
            return self._build_few_shot(question, schema, examples or [])
        elif strategy == "chain_of_thought":
            return self._build_cot(question, schema, **kwargs)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _build_zero_shot(self, question: str, schema: str) -> str:
        return self.ZERO_SHOT_TEMPLATE.format(
            schema=schema,
            question=question,
        )

    def _build_few_shot(
        self, question: str, schema: str, examples: list[dict[str, Any]]
    ) -> str:
        example_strs = []
        for ex in examples:
            example_strs.append(
                self.FEW_SHOT_EXAMPLE_TEMPLATE.format(
                    schema=ex.get("schema", ""),
                    question=ex.get("question", ""),
                    sql=ex.get("query", ""),
                )
            )
        examples_block = "\n---\n".join(example_strs)

        return self.FEW_SHOT_TEMPLATE.format(
            examples=examples_block,
            schema=schema,
            question=question,
        )

    def _build_cot(self, question: str, schema: str, **kwargs) -> str:
        reasoning = kwargs.get("reasoning", "")
        if reasoning:
            return self.COT_TEMPLATE.format(
                schema=schema,
                question=question,
                reasoning=reasoning,
            )
        return self.COT_ZERO_SHOT_TEMPLATE.format(
            schema=schema,
            question=question,
        )
