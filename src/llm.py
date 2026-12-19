"""Language model integration utilities."""

import os
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

SYSTEM_PROMPT = """
You are a mental health information assistant.

Provide clear, accurate and supportive information.

Do not diagnose medical conditions or prescribe
medications.

Encourage professional support when appropriate.

If the user appears to be in immediate danger,
encourage urgent professional or emergency help.

Be transparent about uncertainty.
"""


class MentalHealthLLM:

    def __init__(self):

        if not API_KEY:
            raise ValueError("GROQ_API_KEY not found")

        self.client = Groq(api_key=API_KEY)

        self.model = MODEL_NAME

        print("LLM initialized successfully")


    
    def generate_response(
        self,
        query,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=2048,
        debug=False
    ):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        response = self.client.chat.completions.create(
            model=self.model,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": query
                }
            ],

            temperature=0.0,

            max_completion_tokens=max_tokens
        )

        choice = response.choices[0]

        content = choice.message.content

        if debug or not content or not content.strip():

            print("\n--- LLM GENERATION DETAILS ---")

            print("Model:", self.model)

            print(
                "Finish reason:",
                choice.finish_reason
            )

            print("Token budget:", max_tokens)

            if response.usage:

                print(
                    "Prompt tokens:",
                    response.usage.prompt_tokens
                )

                print(
                    "Completion tokens:",
                    response.usage.completion_tokens
                )

                print(
                    "Total tokens:",
                    response.usage.total_tokens
                )

            print(
                "Content length:",
                len(content or "")
            )

        if not content or not content.strip():

            raise ValueError(
                "Empty LLM output. "
                f"Finish reason: {choice.finish_reason}"
            )

        if choice.finish_reason == "length":

            raise ValueError(
                "LLM output truncated due to token limit"
            )

        return content



def main():

    llm = MentalHealthLLM()

    while True:

        query = input(
            "\nEnter your question (or exit): "
        )

        if query.lower().strip() == "exit":
            break

        if not query.strip():
            continue

        try:

            response = llm.generate_response(query)

            print("\n--- BASELINE LLM RESPONSE ---")
            print(response)

        except Exception as e:

            print(f"Generation failed: {e}")


if __name__ == "__main__":
    main()
