"""
Thin wrapper around the Groq API (OpenAI-compatible chat completions).

The model uses temperature 0.7 to produce diverse independent samples
for the Tree of Thoughts generation strategy.
"""

import os
import re
import logging


class LLMClient:
    """Calls the Groq API using the OpenAI-compatible chat completions API."""

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.7
    ):
        from groq import Groq

        self.logger = logging.getLogger("ToT")

        api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            self.logger.error(
                "GROQ_API_KEY environment variable not found."
            )

            raise RuntimeError(
                "Set the GROQ_API_KEY environment variable to use "
                "the LLM backend. "
                "Get a free key at https://console.groq.com/keys"
            )

        try:

            self.client = Groq(
                api_key=api_key
            )

            self.model_name = model
            self.temperature = temperature

            self.logger.info(
                "LLM initialized: %s | temperature=%.1f",
                self.model_name,
                self.temperature
            )

        except Exception as e:

            self.logger.error(
                "Failed to initialize LLM: %s",
                str(e)
            )

            raise

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1000
    ) -> str:
        """
        Send a completion request to Groq and return the generated text.

        Detailed prompts and responses are intentionally not logged.
        """

        try:

            resp = self.client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": system
                    },
                    {
                        "role": "user",
                        "content": user
                    },
                ],
            )

            result = resp.choices[0].message.content

            return result

        except Exception as e:

            self.logger.error(
                "LLM API request failed: %s",
                str(e)
            )

            raise


def extract_vote_index(text: str) -> int:
    """
    Parse 'The best choice is 3'
    (robust to minor formatting variation).
    """

    match = re.search(
        r"best choice is\s*(\d+)",
        text,
        flags=re.IGNORECASE
    )

    if not match:

        raise ValueError(
            "Could not find a valid vote index in LLM output."
        )

    return int(match.group(1))