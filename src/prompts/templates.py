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

    LORA_ZERO_SHOT_TEMPLATE = """You are a SQL expert. Given the database '{db_id}' and evidence/schema:
{schema}


Write a SQL query to answer this question: {question}
SQL:
"""

    # Matches the SynSQL-Think-916k training format EXACTLY (verified against a
    # dataset sample 2026-05-29). Models SFT'd on SynSQL emit
    # "<think>...</think><answer>SQL</answer>" after the "### Response:" marker,
    # so eval MUST use this prompt + the <answer> extraction in _postprocess_sql.
    # The trailing "### Response:\n" mirrors RESPONSE_MARKER from run_synsql_sft.py.
    SYNSQL_ZERO_SHOT_TEMPLATE = """Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
SQLite

Database Schema:
{schema}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
In your answer, please enclose the generated SQL query in a code block:

```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query.
### Response:
"""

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
        elif strategy == "lora_zero_shot":
            return self._build_lora_zero_shot(question, schema, kwargs.get("db_id", ""))
        elif strategy == "synsql_zero_shot":
            return self.SYNSQL_ZERO_SHOT_TEMPLATE.format(schema=schema, question=question)
        elif strategy == "few_shot":
            return self._build_few_shot(question, schema, examples or [])
        elif strategy in ("chain_of_thought", "cot"):
            return self._build_cot(question, schema, **kwargs)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _build_zero_shot(self, question: str, schema: str) -> str:
        return self.ZERO_SHOT_TEMPLATE.format(
            schema=schema,
            question=question,
        )

    def _build_lora_zero_shot(self, question: str, schema: str, db_id: str) -> str:
        return self.LORA_ZERO_SHOT_TEMPLATE.format(
            schema=schema,
            question=question,
            db_id=db_id,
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
