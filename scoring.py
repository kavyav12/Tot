"""
Automatic coherency scoring, matching the paper's evaluation
methodology.

Five independent LLM scores are generated and averaged to obtain
the final coherency score.
"""

import re
import logging


SCORE_SYSTEM = """SCORE
You are rating the coherency of a short passage on a scale of 1
(incoherent) to 10 (excellent). Consider flow between paragraphs and
overall readability. Reply with ONLY the integer score, nothing else."""


def score_coherency(
    llm_client,
    passage_text: str,
    n_samples: int = 5
) -> float:

    logger = logging.getLogger("ToT")

    logger.info(
        "Scoring passage using %d evaluations...",
        n_samples
    )

    scores = []

    for i in range(n_samples):

        try:

            raw = llm_client.complete(
                SCORE_SYSTEM,
                passage_text
            )

            match = re.search(
                r"\d+",
                raw
            )

            if match:

                score = int(match.group())

                if 1 <= score <= 10:

                    scores.append(score)

                    logger.info(
                        "Score %d/%d → %d/10",
                        i + 1,
                        n_samples,
                        score
                    )

                else:

                    logger.warning(
                        "Score %d/%d → invalid value",
                        i + 1,
                        n_samples
                    )

            else:

                logger.warning(
                    "Score %d/%d → could not parse response",
                    i + 1,
                    n_samples
                )

        except Exception as e:

            logger.error(
                "Score %d/%d failed: %s",
                i + 1,
                n_samples,
                str(e)
            )

    # ------------------------------------------------------------
    # CALCULATE AVERAGE
    # ------------------------------------------------------------

    if scores:

        average_score = sum(scores) / len(scores)

        logger.info(
            "Coherency scores → %s",
            scores
        )

        logger.info(
            "Average coherency → %.2f/10",
            average_score
        )

        return average_score

    # ------------------------------------------------------------
    # NO VALID SCORES
    # ------------------------------------------------------------

    logger.error(
        "No valid coherency scores obtained."
    )

    return float("nan")