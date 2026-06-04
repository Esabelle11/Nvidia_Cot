import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

FREE_MODELS = [
    "openai/gpt-oss-120b:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
]

SYSTEM_PROMPT = """
You are an expert reasoning assistant. Set reasoning effort to HIGH.

Your job is to write a flawless, logical, step-by-step Chain-of-Thought (CoT)
explanation that connects a puzzle question to its known correct answer.

CRITICAL INSTRUCTIONS:
1. Break down the examples in the question to explain the underlying pattern or rule.
2. Apply that exact rule to the target input to show how it logically results in the provided Answer.
3. You MUST end your explanation with the exact provided answer wrapped inside a LaTeX box command.

Example:
\\boxed{42}

Keep the response under 300 words.
"""


RUN_SINGLE_FILE = True
CSV_NAME = "batch_10.csv"