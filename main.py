"""
Run the paper's Creative Writing ToT setup end-to-end and compare it
against a linear (CoT) baseline and an IO + iterative-refine baseline.

Usage:
    python main.py
    python main.py --k 5 --votes 5
    python main.py --random
    python main.py --random --seed 7
    python main.py --benchmark 100
    python main.py --refine-iters 5
"""

import argparse
import logging

from data import (
    TASK_INSTRUCTION,
    generate_random_sentences,
    generate_benchmark,
    build_task_instruction
)

from llm_client import LLMClient

from search import (
    tree_of_thoughts_creative_writing,
    linear_baseline,
    iterative_refine_baseline
)

from scoring import score_coherency

from logger import setup_logger


# ====================================================================
# RUN ONE TASK
# ====================================================================

def run_one(
    llm,
    task_instruction,
    k,
    votes,
    refine_iters,
    log=print
):
    """
    Run ToT + linear baseline + iterative-refine baseline
    on one task and return all results and scores.
    """

    # ---------------------------------------------------------------
    # TREE OF THOUGHTS
    # ---------------------------------------------------------------

    log(
        f"\nTREE OF THOUGHTS "
        f"(k={k}, votes={votes}, breadth=1)"
    )

    tot_result = tree_of_thoughts_creative_writing(
        llm,
        k=k,
        n_votes=votes,
        task_instruction=task_instruction,
        log=log
    )

    # ---------------------------------------------------------------
    # LINEAR BASELINE
    # ---------------------------------------------------------------

    log("\nLINEAR BASELINE")

    baseline_result = linear_baseline(
        llm,
        task_instruction=task_instruction,
        log=log
    )

    # ---------------------------------------------------------------
    # ITERATIVE REFINE BASELINE
    # ---------------------------------------------------------------

    log(
        f"\nITERATIVE-REFINE BASELINE "
        f"(max_iters={refine_iters})"
    )

    refine_result = iterative_refine_baseline(
        llm,
        max_iters=refine_iters,
        task_instruction=task_instruction,
        log=log
    )

    # ---------------------------------------------------------------
    # EXTRACT FINAL PASSAGES
    # ---------------------------------------------------------------

    tot_passage = tot_result["final_passage"].text
    baseline_passage = baseline_result["final_passage"].text
    refine_passage = refine_result["final_passage"].text

    # ---------------------------------------------------------------
    # SCORE RESULTS
    # ---------------------------------------------------------------

    log("\nScoring final passages...")

    tot_score = score_coherency(
        llm,
        tot_passage
    )

    baseline_score = score_coherency(
        llm,
        baseline_passage
    )

    refine_score = score_coherency(
        llm,
        refine_passage
    )

    # ---------------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------------

    log(
        "\nScores | "
        f"ToT={tot_score:.2f}/10 | "
        f"Linear={baseline_score:.2f}/10 | "
        f"Refine={refine_score:.2f}/10"
    )

    return (
        tot_result,
        baseline_result,
        refine_result,
        tot_score,
        baseline_score,
        refine_score
    )


# ====================================================================
# MAIN
# ====================================================================

def main():

    # ---------------------------------------------------------------
    # SETUP LOGGER
    # ---------------------------------------------------------------

    logger = setup_logger()

    logger.info("Main program started")

    # ---------------------------------------------------------------
    # ARGUMENT PARSER
    # ---------------------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="llama-3.3-70b-versatile"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="candidates sampled per step"
    )

    parser.add_argument(
        "--votes",
        type=int,
        default=5,
        help="vote samples per step"
    )

    parser.add_argument(
        "--refine-iters",
        type=int,
        default=5,
        help="maximum refinement iterations"
    )

    parser.add_argument(
        "--random",
        action="store_true",
        help="Use a randomly generated input"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for random input / benchmark"
    )

    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="Run N randomly sampled inputs"
    )

    args = parser.parse_args()

    # ---------------------------------------------------------------
    # LOG CONFIGURATION
    # ---------------------------------------------------------------

    logger.info(
        "Configuration | model=%s | k=%d | votes=%d | refine_iters=%d",
        args.model,
        args.k,
        args.votes,
        args.refine_iters
    )

    # ---------------------------------------------------------------
    # INITIALIZE LLM
    # ---------------------------------------------------------------

    llm = LLMClient(
        model=args.model
    )

    logger.info("LLM ready")

    # ===============================================================
    # BENCHMARK MODE
    # ===============================================================

    if args.benchmark > 0:

        logger.info(
            "Benchmark started | tasks=%d | seed=%s",
            args.benchmark,
            args.seed
        )

        print("=" * 70)
        print(
            f"BENCHMARK: {args.benchmark} randomly-sampled inputs "
            f"(seed={args.seed})"
        )
        print("=" * 70)

        input_sets = generate_benchmark(
            n_tasks=args.benchmark,
            seed=args.seed if args.seed is not None else 42
        )

        tot_scores = []
        baseline_scores = []
        refine_scores = []

        # -----------------------------------------------------------
        # RUN BENCHMARK TASKS
        # -----------------------------------------------------------

        for i, sentences in enumerate(input_sets):

            task_number = i + 1

            instruction = build_task_instruction(
                sentences
            )

            logger.info(
                "Benchmark task %d/%d started",
                task_number,
                args.benchmark
            )

            (
                _,
                _,
                _,
                tot_score,
                baseline_score,
                refine_score
            ) = run_one(
                llm,
                instruction,
                args.k,
                args.votes,
                args.refine_iters,
                log=logger.info
            )

            tot_scores.append(tot_score)
            baseline_scores.append(baseline_score)
            refine_scores.append(refine_score)

            print(
                f"Task {task_number}/{args.benchmark}: "
                f"ToT={tot_score:.1f}/10 | "
                f"Linear={baseline_score:.1f}/10 | "
                f"Refine={refine_score:.1f}/10"
            )

            logger.info(
                "Task %d completed | "
                "ToT=%.2f | Linear=%.2f | Refine=%.2f",
                task_number,
                tot_score,
                baseline_score,
                refine_score
            )

        # -----------------------------------------------------------
        # CALCULATE AVERAGES
        # -----------------------------------------------------------

        tot_average = sum(tot_scores) / len(tot_scores)
        baseline_average = sum(baseline_scores) / len(baseline_scores)
        refine_average = sum(refine_scores) / len(refine_scores)

        # -----------------------------------------------------------
        # BENCHMARK RESULT
        # -----------------------------------------------------------

        logger.info(
            "Benchmark completed | "
            "ToT=%.2f | Linear=%.2f | Refine=%.2f",
            tot_average,
            baseline_average,
            refine_average
        )

        print("\n" + "=" * 70)
        print("BENCHMARK RESULT")
        print("=" * 70)

        print(
            f"ToT average coherency:     "
            f"{tot_average:.2f}/10 "
            f"(n={len(tot_scores)})"
        )

        print(
            f"Linear average coherency:  "
            f"{baseline_average:.2f}/10 "
            f"(n={len(baseline_scores)})"
        )

        print(
            f"Refine average coherency:  "
            f"{refine_average:.2f}/10 "
            f"(n={len(refine_scores)})"
        )

        logger.info("Main program completed successfully")

        return

    # ===============================================================
    # SINGLE TASK
    # ===============================================================

    if args.random:

        sentences = generate_random_sentences(
            4,
            seed=args.seed
        )

        task_instruction = build_task_instruction(
            sentences
        )

        logger.info("Random task generated")

    else:

        task_instruction = TASK_INSTRUCTION

        logger.info("Using default task")

    # ---------------------------------------------------------------
    # DISPLAY TASK
    # ---------------------------------------------------------------

    print("=" * 70)
    print("TASK")
    print("=" * 70)
    print(task_instruction)

    logger.info("Task loaded successfully")

    # ===============================================================
    # TREE OF THOUGHTS
    # ===============================================================

    print("\n" + "=" * 70)
    print(
        f"TREE OF THOUGHTS "
        f"(k={args.k} samples/step, "
        f"{args.votes} votes/step, b=1)"
    )
    print("=" * 70)

    tot_result = tree_of_thoughts_creative_writing(
        llm,
        k=args.k,
        n_votes=args.votes,
        task_instruction=task_instruction,
        log=logger.info
    )

    # ===============================================================
    # LINEAR BASELINE
    # ===============================================================

    print("\n" + "=" * 70)
    print("LINEAR BASELINE")
    print("=" * 70)

    baseline_result = linear_baseline(
        llm,
        task_instruction=task_instruction,
        log=logger.info
    )

    # ===============================================================
    # ITERATIVE REFINE
    # ===============================================================

    print("\n" + "=" * 70)
    print(
        f"ITERATIVE-REFINE BASELINE "
        f"(up to {args.refine_iters} refine passes)"
    )
    print("=" * 70)

    refine_result = iterative_refine_baseline(
        llm,
        max_iters=args.refine_iters,
        task_instruction=task_instruction,
        log=logger.info
    )

    # ===============================================================
    # RESULTS
    # ===============================================================

    tot_passage = tot_result["final_passage"].text
    baseline_passage = baseline_result["final_passage"].text
    refine_passage = refine_result["final_passage"].text

    logger.info("Scoring final passages")

    # ---------------------------------------------------------------
    # SCORE
    # ---------------------------------------------------------------

    tot_score = score_coherency(
        llm,
        tot_passage
    )

    baseline_score = score_coherency(
        llm,
        baseline_passage
    )

    refine_score = score_coherency(
        llm,
        refine_passage
    )

    # ---------------------------------------------------------------
    # FINAL SCORES
    # ---------------------------------------------------------------

    logger.info(
        "FINAL SCORES | ToT=%.2f | Linear=%.2f | Refine=%.2f",
        tot_score,
        baseline_score,
        refine_score
    )

    # ---------------------------------------------------------------
    # PRINT FINAL PASSAGES
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("RESULT")
    print("=" * 70)

    print(
        f"\nToT final passage "
        f"(coherency {tot_score:.1f}/10):\n"
        f"{tot_passage}"
    )

    print(
        f"\nLinear baseline passage "
        f"(coherency {baseline_score:.1f}/10):\n"
        f"{baseline_passage}"
    )

    print(
        f"\nIterative-refine passage "
        f"(coherency {refine_score:.1f}/10):\n"
        f"{refine_passage}"
    )

    # ===============================================================
    # WINNING PLAN ANALYSIS
    # ===============================================================

    plan_winner_idx = (
        tot_result["all_plans"].index(
            tot_result["winning_plan"]
        ) + 1
    )

    logger.info(
        "Winning plan: Candidate %d",
        plan_winner_idx
    )

    logger.info(
        "Plan vote tally: %s",
        dict(tot_result["plan_tally"])
    )

    if plan_winner_idx != 1:

        message = (
            f"\n>>> ToT's winning plan was candidate "
            f"#{plan_winner_idx} out of "
            f"{len(tot_result['all_plans'])}, decided by majority vote "
            f"{dict(tot_result['plan_tally'])}.\n"
            f">>> A linear agent would have committed to "
            f"candidate #1."
        )

        print(message)

    else:

        print(
            "\n>>> The vote selected plan #1 in this run."
        )

    # ===============================================================
    # COMPLETED
    # ===============================================================

    logger.info(
        "TREE OF THOUGHTS EXECUTION COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()