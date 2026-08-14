"""
Task data for the ToT Creative Writing task (paper Section 4.2).

The task: given 4 unrelated sentences, write a coherent passage of 4
paragraphs such that paragraph i ends with input sentence i.

The paper samples its 4-sentence inputs from randomwordgenerator.com
(100 inputs total, no ground-truth passage exists for any of them --
success is judged by coherency, not correctness). That site itself
works by drawing from a curated bank of standalone sentences rather
than generating text from a grammar -- so `generate_random_sentences`
below reproduces that same "sample from a bank" behaviour locally
(we have no network access here to hit the real site).

INPUT_SENTENCES / TASK_INSTRUCTION remain the fixed default single
input set used by earlier versions of this code, kept for backward
compatibility. Use `generate_random_sentences` / `generate_benchmark`
to get new, randomly-sampled input sets (including the full 100-input
benchmark the paper uses for its Section 4.2 aggregate numbers).
"""

import random

# A bank of standalone, mutually-unrelated sentences in the same spirit
# as the paper's own examples (Figure 4: "It isn't difficult to do a
# handstand if you just stand on your hands.", "It caught him off guard
# that space smelled of seared steak.", etc.) -- quirky, self-contained,
# with no shared characters or plot, exactly what randomwordgenerator.com
# hands out. Kept large enough that 4-sentence draws rarely repeat across
# different tasks in a 100-task benchmark.
_SENTENCE_BANK = [
    "The last time I saw him, he was heading straight for the mountains.",
    "It became clear that the ocean was not as calm as it seemed.",
    "As the phone rang, she knew this call would change everything.",
    "By the time he opened his eyes, the storm had already passed.",
    "It isn't difficult to do a handstand if you just stand on your hands.",
    "It caught him off guard that space smelled of seared steak.",
    "When she didn't like a guy who was trying to pick her up, she started using sign language.",
    "Each person who knows you has a different perception of who you are.",
    "The old lighthouse keeper had never once seen the ship he was warning.",
    "Nobody at the office believed the vending machine could actually talk.",
    "She kept a jar of buttons that once belonged to coats she never owned.",
    "The recipe called for three eggs, but he only trusted odd numbers.",
    "A single crow followed the mail truck for eleven blocks every morning.",
    "He learned to juggle oranges the same summer he learned to lie.",
    "The library smelled like rain even on the driest days of August.",
    "Her grandmother's watch had stopped at the exact minute she was born.",
    "The dog refused to walk past the third streetlamp on Maple Avenue.",
    "Somewhere in the attic was a map that led back to itself.",
    "He always tipped the barber double, but never said a word to him.",
    "The last bus of the night was driven by a man who hummed opera.",
    "She painted the fence blue because the paint can was already open.",
    "A stranger left a chess piece on the windowsill every Sunday.",
    "The bakery closed early whenever the baker dreamed of rain.",
    "He collected the seeds of fruit he had never actually eaten.",
    "The twins spoke a language only their houseplants understood.",
    "Every clock in the hotel ran exactly four minutes fast, on purpose.",
    "She never trusted a staircase that curved to the left.",
    "The astronaut's favorite sound was the hum of the refrigerator at home.",
    "A single sock reappeared in his drawer no matter how many times he threw it out.",
    "The fisherman kept notebooks full of names for waves that had no names.",
    "Her umbrella had survived three marriages and one hurricane.",
    "The violinist practiced only during thunderstorms, never on quiet nights.",
    "He wrote letters to his younger self and mailed them to strangers instead.",
    "The garden gnome had gone missing the same week the mayor did.",
    "She could tell the time of day by which neighbor's radio was playing.",
    "The elevator in his building only ever stopped on floors that didn't exist.",
    "A photograph of the ocean hung in every room except the one facing it.",
    "The night shift nurse fed the stray cats a different name each week.",
    "He measured his life in the number of umbrellas he had lost.",
    "The chess club met in secret, though nobody remembered why anymore.",
    "Her coffee always went cold before she remembered she had made it.",
]

INPUT_SENTENCES = [
    "The last time I saw him, he was heading straight for the mountains.",
    "It became clear that the ocean was not as calm as it seemed.",
    "As the phone rang, she knew this call would change everything.",
    "By the time he opened his eyes, the storm had already passed.",
]


def build_task_instruction(sentences: list) -> str:
    """Format any 4 (or n) end-sentences into the paper's instruction wording."""
    return (
        "Write a coherent passage of 4 short paragraphs. "
        "The end sentence of each paragraph must be, respectively:\n"
        + "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    )


def generate_random_sentences(n: int = 4, seed: int = None) -> list:
    """
    Sample n mutually-unrelated sentences without replacement, mirroring
    how randomwordgenerator.com itself works (a bank of standalone
    sentences, randomly drawn -- not a generative grammar).

    seed=None -> non-reproducible (uses OS entropy, a fresh set each call).
    seed=<int> -> reproducible, same n sentences every time.
    """
    if n > len(_SENTENCE_BANK):
        raise ValueError(
            f"Only {len(_SENTENCE_BANK)} sentences in the bank; asked for {n}."
        )
    rng = random.Random(seed)
    return rng.sample(_SENTENCE_BANK, n)


def generate_benchmark(n_tasks: int = 100, seed: int = 42) -> list:
    """
    Generate n_tasks independent 4-sentence input sets -- the paper's own
    Section 4.2 benchmark setup: "We sample random sentences from
    randomwordgenerator.com to form 100 inputs". Returns a list of
    4-sentence lists; feed each through build_task_instruction() to get
    the instruction text for one task.
    """
    rng = random.Random(seed)
    return [rng.sample(_SENTENCE_BANK, 4) for _ in range(n_tasks)]


TASK_INSTRUCTION = build_task_instruction(INPUT_SENTENCES)
