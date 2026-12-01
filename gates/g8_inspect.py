"""Gate G8, Inspect AI half: tiny reasoning task with exact-match answers.
Run: LOCAL_BASE_URL=http://127.0.0.1:8080/v1 LOCAL_API_KEY=none inspect eval gates/g8_inspect.py --model openai-api/local/qwen38"""
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message

QS = [("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost?", "5"),
      ("How many positive divisors does 360 have?", "24"),
      ("What is the next number: 2, 6, 12, 20, 30, ?", "42")]


@task
def g8_reasoning():
    return Task(dataset=[Sample(input=q, target=a) for q, a in QS],
                solver=[system_message("Give the final answer on the last line as: ANSWER: <number>"), generate()],
                scorer=match(location="end", numeric=True))
