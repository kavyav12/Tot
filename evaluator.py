"""
State Evaluator -- V(p_theta, S), "vote" strategy.

Uses independent LLM votes to compare candidate states and keeps
the majority-voted candidate.
"""

from collections import Counter
import logging

from llm_client import extract_vote_index


VOTE_SYSTEM = """VOTE
You are comparing several candidates for the same creative writing
task. Analyze each candidate below in detail -- how well it satisfies
the instruction and how promising it is as the basis for a great final
passage -- then decide which ONE is the most promising to continue
with. Conclude your response with a final line in exactly this form:
"The best choice is s", where s is the candidate number."""


class VoteEvaluator:

    def __init__(self, llm_client, n_votes: int = 5):
        self.llm = llm_client
        self.n_votes = n_votes
        self.logger = logging.getLogger("ToT")

    def vote(
        self,
        candidates: list,
        instruction: str,
        label: str = "candidate"
    ) -> tuple:

        # ---------------------------------------------------------
        # START VOTING
        # ---------------------------------------------------------

        self.logger.info(
            "Voting on %d %s candidates using %d votes...",
            len(candidates),
            label,
            self.n_votes
        )

        blocks = "\n\n".join(
            f"Choice {i + 1}:\n{node.text}"
            for i, node in enumerate(candidates)
        )

        user = (
            f"Instruction:\n{instruction}\n\n"
            f"{blocks}"
        )

        tally = Counter()

        # ---------------------------------------------------------
        # COLLECT VOTES
        # ---------------------------------------------------------

        for vote_number in range(1, self.n_votes + 1):

            try:
                raw = self.llm.complete(
                    VOTE_SYSTEM,
                    user
                )

                idx = extract_vote_index(raw)

                if 1 <= idx <= len(candidates):

                    tally[idx] += 1

                    self.logger.info(
                        "Vote %d/%d → Candidate %d",
                        vote_number,
                        self.n_votes,
                        idx
                    )

                else:

                    self.logger.warning(
                        "Vote %d/%d → Invalid candidate %d",
                        vote_number,
                        self.n_votes,
                        idx
                    )

            except ValueError:

                self.logger.warning(
                    "Vote %d/%d → Could not parse response",
                    vote_number,
                    self.n_votes
                )

            except Exception as e:

                self.logger.error(
                    "Vote %d/%d failed: %s",
                    vote_number,
                    self.n_votes,
                    str(e)
                )

        # ---------------------------------------------------------
        # CHECK VOTES
        # ---------------------------------------------------------

        if not tally:

            self.logger.error(
                "No valid votes received."
            )

            raise RuntimeError(
                "No valid votes were received from the LLM."
            )

        # ---------------------------------------------------------
        # UPDATE VOTE COUNTS
        # ---------------------------------------------------------

        for i, node in enumerate(candidates, start=1):
            node.votes = tally.get(i, 0)

        # ---------------------------------------------------------
        # DETERMINE WINNER
        # ---------------------------------------------------------

        winner_idx = tally.most_common(1)[0][0]
        winner = candidates[winner_idx - 1]

        self.logger.info(
            "Vote tally → %s",
            dict(tally)
        )

        self.logger.info(
            "Winner → Candidate %d (%d votes)",
            winner_idx,
            winner.votes
        )

        # ---------------------------------------------------------
        # PRUNE LOSING CANDIDATES
        # ---------------------------------------------------------

        pruned = len(candidates) - 1

        self.logger.info(
            "Pruned → %d losing %s",
            pruned,
            label
        )

        return winner, tally