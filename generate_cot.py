import asyncio
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI
import time


from config import (
    CSV_NAME,
    OPENROUTER_API_KEY,
    FREE_MODELS,
    SYSTEM_PROMPT,
    RUN_SINGLE_FILE,
)

# ==================================================
# Paths
# ==================================================

INPUT_DIR = Path("dataset/input")
OUTPUT_DIR = Path("dataset/output")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# Client
# ==================================================

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)

# ==================================================
# LLM
# ==================================================

async def generate_perfect_cot(
    row_index: int,
    question: str,
    answer: str
):
    user_content = f"""
QUESTION:
{question}

KNOWN CORRECT ANSWER:
{answer}

Generate the step-by-step reasoning leading to this exact answer.
"""

    for model_name in FREE_MODELS:
        try:
            response = await client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": user_content
                    }
                ]
            )

            return (
                response.choices[0].message.content,
                model_name
            )

        except Exception as e:
            print(
                f"[Row {row_index}] "
                f"{model_name} failed: {e}"
            )

    return "ERROR: All models failed.", "NONE"

# ==================================================
# Batch Processing
# ==================================================

async def process_file(input_file: Path):

    output_file = (
        OUTPUT_DIR /
        f"{input_file.stem}_reasoning.csv"
    )

    print(f"\nProcessing: {input_file.name}")

    df = pd.read_csv(input_file)

    if output_file.exists():

        old_df = pd.read_csv(output_file)

        if "cot_response" in old_df.columns:
            df["cot_response"] = old_df["cot_response"]
            df["llm_model"] = old_df["llm_model"]

    else:

        df["cot_response"] = None
        df["llm_model"] = None

    total_rows = len(df)

    start_time = time.time()


    for idx, row in df.iterrows():


        existing = row.get("cot_response")

        if (
            pd.notna(existing)
            and not str(existing).startswith("ERROR")
        ):
            continue

        cot, model_name = await generate_perfect_cot(
            idx,
            row["prompt"],
            row["answer"]
        )

        df.at[idx, "cot_response"] = cot
        df.at[idx, "llm_model"] = model_name

        # checkpoint every row
        df.to_csv(output_file, index=False)

        elapsed = time.time() - start_time

        completed = idx + 1
        avg_per_row = elapsed / completed

        remaining_rows = total_rows - completed
        eta_seconds = avg_per_row * remaining_rows

        print(
            f"{input_file.name} "
            f"[{completed}/{total_rows}] "
            f"Elapsed: {elapsed/60:.1f} min | "
            f"ETA: {eta_seconds/60:.1f} min",
            end="\r"
        )


        # OpenRouter free-tier throttle
        await asyncio.sleep(3.5)

    print(f"\nSaved: {output_file}")

# ==================================================
# Main
# ==================================================
async def main():

    if RUN_SINGLE_FILE:

        file_path = INPUT_DIR / CSV_NAME

        if not file_path.exists():
            print(f"File not found: {file_path}")
            return

        await process_file(file_path)

    else:

        files = sorted(INPUT_DIR.glob("*.csv"))

        if not files:
            print("No CSV files found.")
            return

        print(f"Found {len(files)} files")

        for file in files:
            await process_file(file)

    print("\nDone.")

if __name__ == "__main__":
    asyncio.run(main())