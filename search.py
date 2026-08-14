"""
Search algorithm for Creative Writing ToT.

Implements the Creative Writing Tree of Thoughts setup:

    Step 1:
        Generate k candidate plans
        Vote across plans
        Keep the winning plan

    Step 2:
        Generate k passages from the winning plan
        Vote across passages
        Keep the winning passage

Breadth limit b=1 is used at both steps.
"""

import logging

from data import TASK_INSTRUCTION
from tree import make_root, Node
from generator import ThoughtGenerator
from evaluator import VoteEvaluator


# ====================================================================
# TREE OF THOUGHTS
# ====================================================================

def tree_of_thoughts_creative_writing(
    llm_client,
    k=5,
    n_votes=5,
    task_instruction=TASK_INSTRUCTION,
    log=print
):
    """
    Run the Creative Writing Tree of Thoughts search.

    Returns:
        final_passage
        winning_plan
        all generated plans
        all generated passages
        vote tallies
        root node
    """

    logger = logging.getLogger("ToT")

    # ---------------------------------------------------------------
    # INITIALIZATION
    # ---------------------------------------------------------------

    logger.info(
        "TREE OF THOUGHTS STARTED | k=%d | votes=%d | breadth=1",
        k,
        n_votes
    )

    generator = ThoughtGenerator(
        llm_client,
        k=k
    )

    evaluator = VoteEvaluator(
        llm_client,
        n_votes=n_votes
    )

    root = make_root()

    # ===============================================================
    # STEP 1: GENERATE PLANS
    # ===============================================================

    logger.info(
        "STEP 1: Generate %d candidate plans",
        k
    )

    plans = generator.sample_plans(
        root,
        task_instruction=task_instruction
    )

    root.children = plans

    logger.info(
        "STEP 1: %d plans generated",
        len(plans)
    )

    # ===============================================================
    # STEP 1: VOTE
    # ===============================================================

    logger.info(
        "STEP 1: Voting on plans"
    )

    winning_plan, plan_tally = evaluator.vote(
        plans,
        task_instruction,
        label="plan"
    )

    logger.info(
        "STEP 1: Winner = Plan %d | votes=%d",
        plans.index(winning_plan) + 1,
        winning_plan.votes
    )

    logger.info(
        "STEP 1: Pruned %d losing plans",
        len(plans) - 1
    )

    # ===============================================================
    # STEP 2: GENERATE PASSAGES
    # ===============================================================

    logger.info(
        "STEP 2: Generate %d candidate passages",
        k
    )

    passages = generator.sample_passages(
        winning_plan,
        task_instruction=task_instruction
    )

    winning_plan.children = passages

    logger.info(
        "STEP 2: %d passages generated",
        len(passages)
    )

    # ===============================================================
    # STEP 2: VOTE
    # ===============================================================

    logger.info(
        "STEP 2: Voting on passages"
    )

    passage_instruction = (
        f"{task_instruction}\n\n"
        f"Based on plan:\n{winning_plan.text}"
    )

    winning_passage, passage_tally = evaluator.vote(
        passages,
        passage_instruction,
        label="passage"
    )

    logger.info(
        "STEP 2: Winner = Passage %d | votes=%d",
        passages.index(winning_passage) + 1,
        winning_passage.votes
    )

    logger.info(
        "STEP 2: Pruned %d losing passages",
        len(passages) - 1
    )

    # ===============================================================
    # FINAL RESULT
    # ===============================================================

    logger.info(
        "TREE OF THOUGHTS COMPLETED"
    )

    return {
        "final_passage": winning_passage,
        "winning_plan": winning_plan,
        "all_plans": plans,
        "all_passages": passages,
        "plan_tally": plan_tally,
        "passage_tally": passage_tally,
        "root": root,
    }


# ====================================================================
# LINEAR BASELINE
# ====================================================================

def linear_baseline(
    llm_client,
    task_instruction=TASK_INSTRUCTION,
    log=print
):
    """
    Single non-branching CoT-style trace:
    one plan followed by one passage.
    """

    logger = logging.getLogger("ToT")

    logger.info(
        "LINEAR BASELINE STARTED"
    )

    generator = ThoughtGenerator(
        llm_client,
        k=1
    )

    root = make_root()

    # Generate one plan
    plan = generator.sample_plans(
        root,
        task_instruction=task_instruction
    )[0]

    logger.info(
        "Linear baseline: plan generated"
    )

    # Generate one passage
    passage = generator.sample_passages(
        plan,
        task_instruction=task_instruction
    )[0]

    logger.info(
        "Linear baseline: passage generated"
    )

    logger.info(
        "LINEAR BASELINE COMPLETED"
    )

    return {
        "final_passage": passage,
        "plan": plan
    }


# ====================================================================
# ITERATIVE REFINE BASELINE
# ====================================================================

def iterative_refine_baseline(
    llm_client,
    max_iters=5,
    task_instruction=TASK_INSTRUCTION,
    log=print
):
    """
    IO + iterative-refine baseline.

    Starts with one direct passage and repeatedly refines it until
    PERFECT is returned or max_iters is reached.
    """

    logger = logging.getLogger("ToT")

    logger.info(
        "ITERATIVE-REFINE BASELINE STARTED | max_iters=%d",
        max_iters
    )

    generator = ThoughtGenerator(
        llm_client,
        k=1
    )

    root = make_root()

    # ---------------------------------------------------------------
    # INITIAL IO SAMPLE
    # ---------------------------------------------------------------

    current = generator.sample_io_passage(
        root,
        task_instruction=task_instruction
    )

    logger.info(
        "Initial IO passage generated"
    )

    history = [
        current.text
    ]

    iters_run = 0
    stopped_early = False

    # ---------------------------------------------------------------
    # REFINEMENT LOOP
    # ---------------------------------------------------------------

    for i in range(max_iters):

        iteration = i + 1

        status, refined_text = generator.refine_passage(
            current,
            task_instruction=task_instruction
        )

        iters_run += 1

        if status == "perfect":

            logger.info(
                "Refinement %d/%d → PERFECT",
                iteration,
                max_iters
            )

            stopped_early = True
            break

        # Create refined node
        current = Node(
            id=f"{current.id}.refine{i}",
            parent=current,
            depth=current.depth + 1,
            kind="passage",
            text=refined_text,
        )

        history.append(
            current.text
        )

        logger.info(
            "Refinement %d/%d → passage refined",
            iteration,
            max_iters
        )

    # ---------------------------------------------------------------
    # FINAL RESULT
    # ---------------------------------------------------------------

    logger.info(
        "ITERATIVE-REFINE COMPLETED | iterations=%d | stopped_early=%s",
        iters_run,
        stopped_early
    )

    return {
        "final_passage": current,
        "history": history,
        "iters_run": iters_run,
        "stopped_early": stopped_early,
    }