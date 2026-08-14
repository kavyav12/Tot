"""
Thought Generator -- G(p_theta, s, k), "sample" strategy.
"""

from data import TASK_INSTRUCTION
from tree import Node
import logging


PLAN_SYSTEM = """SAMPLE_PLAN
You are drafting a short writing plan for a creative writing task.
Read the instruction and propose ONE short plan (a few sentences) for
how a 4-paragraph passage could satisfy it -- e.g. what happens in
each paragraph and how the 4 required end-sentences will be worked in
naturally. Return only the plan text, nothing else."""


PASSAGE_SYSTEM = """SAMPLE_PASSAGE
You are writing a full passage from a writing plan for a creative
writing task. Read the instruction and the chosen plan, then write ONE
complete 4-paragraph passage that follows the plan and ends each
paragraph with the corresponding required sentence, in order, verbatim.
Return only the passage text, nothing else."""


IO_PASSAGE_SYSTEM = """SAMPLE_IO_PASSAGE
You are writing a full passage directly for a creative writing task,
with no separate planning step. Read the instruction and write ONE
complete 4-paragraph passage that ends each paragraph with the
corresponding required sentence, in order, verbatim.
Return only the passage text, nothing else."""


REFINE_SYSTEM = """REFINE
You are reviewing a passage written for a creative writing task.
Read the instruction and the current passage. If the passage is
already perfectly coherent, reply with exactly the single word:
PERFECT
Otherwise, write ONE complete refined passage that improves its
coherence while still satisfying the instruction (same 4 required
end-sentences, in order, verbatim). Return only PERFECT, or only the
refined passage text -- nothing else, no preamble."""


class ThoughtGenerator:

    def __init__(self, llm_client, k: int = 5):
        self.llm = llm_client
        self.k = k
        self.logger = logging.getLogger("ToT")

    # ================================================================
    # PLAN GENERATION
    # ================================================================

    def sample_plans(
        self,
        parent: Node,
        task_instruction: str = TASK_INSTRUCTION
    ) -> list:

        self.logger.info(
            "Generating %d candidate plans...",
            self.k
        )

        plans = []

        for i in range(self.k):

            try:
                text = self.llm.complete(
                    PLAN_SYSTEM,
                    task_instruction
                ).strip()

                plans.append(
                    Node(
                        id=f"{parent.id}.plan{i}",
                        parent=parent,
                        depth=1,
                        kind="plan",
                        text=text
                    )
                )

                self.logger.info(
                    "✓ Plan %d generated",
                    i + 1
                )

            except Exception as e:

                self.logger.error(
                    "Plan %d generation failed: %s",
                    i + 1,
                    str(e)
                )

                raise

        self.logger.info(
            "%d candidate plans generated successfully.",
            len(plans)
        )

        return plans

    # ================================================================
    # PASSAGE GENERATION
    # ================================================================

    def sample_passages(
        self,
        plan_node: Node,
        task_instruction: str = TASK_INSTRUCTION
    ) -> list:

        self.logger.info(
            "Generating %d candidate passages...",
            self.k
        )

        user = (
            f"{task_instruction}\n\n"
            f"Chosen plan:\n{plan_node.text}"
        )

        passages = []

        for i in range(self.k):

            try:
                text = self.llm.complete(
                    PASSAGE_SYSTEM,
                    user
                ).strip()

                passages.append(
                    Node(
                        id=f"{plan_node.id}.passage{i}",
                        parent=plan_node,
                        depth=2,
                        kind="passage",
                        text=text
                    )
                )

                self.logger.info(
                    "✓ Passage %d generated",
                    i + 1
                )

            except Exception as e:

                self.logger.error(
                    "Passage %d generation failed: %s",
                    i + 1,
                    str(e)
                )

                raise

        self.logger.info(
            "%d candidate passages generated successfully.",
            len(passages)
        )

        return passages

    # ================================================================
    # IO BASELINE
    # ================================================================

    def sample_io_passage(
        self,
        parent: Node,
        task_instruction: str = TASK_INSTRUCTION
    ) -> Node:

        self.logger.info(
            "Generating initial IO passage..."
        )

        try:

            text = self.llm.complete(
                IO_PASSAGE_SYSTEM,
                task_instruction
            ).strip()

            node = Node(
                id=f"{parent.id}.io0",
                parent=parent,
                depth=1,
                kind="passage",
                text=text
            )

            self.logger.info(
                "✓ Initial IO passage generated"
            )

            return node

        except Exception as e:

            self.logger.error(
                "IO passage generation failed: %s",
                str(e)
            )

            raise

    # ================================================================
    # ITERATIVE REFINE
    # ================================================================

    def refine_passage(
        self,
        passage_node: Node,
        task_instruction: str = TASK_INSTRUCTION
    ) -> tuple:

        user = (
            f"{task_instruction}\n\n"
            f"Current passage:\n{passage_node.text}"
        )

        try:

            raw = self.llm.complete(
                REFINE_SYSTEM,
                user
            ).strip()

            if raw.upper().startswith("PERFECT"):

                self.logger.info(
                    "Refinement result → PERFECT"
                )

                return ("perfect", None)

            self.logger.info(
                "Refinement result → passage refined"
            )

            return ("refined", raw)

        except Exception as e:

            self.logger.error(
                "Refinement failed: %s",
                str(e)
            )

            raise