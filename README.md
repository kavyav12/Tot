# Tree of Thoughts — Creative Writing

An implementation of Tree of Thoughts (Yao et al., NeurIPS 2023,
[arXiv:2305.10601](https://arxiv.org/abs/2305.10601)), specifically
the **Creative Writing** task as described in Section 4.2 of the paper.

## The task (as specified in the paper)

Input: 4 unrelated sentences. Output: a coherent passage of 4 short
paragraphs, where paragraph *i* ends with input sentence *i*. The
paper notes there is no ground-truth output — success is judged by
passage coherency, which is exactly why this task is used to showcase
the paper's **vote** evaluation strategy rather than **value** (direct
scoring is hard for "is this coherent?"; comparing candidates against
each other is easier).

## Setup

```bash
pip install groq
export GROQ_API_KEY=gsk_...
```

Get a free key at [console.groq.com/keys](https://console.groq.com/keys).

## Running

```bash
python main.py                    # real LLM calls, paper defaults (k=5, 5 votes/step)
python main.py --mock             # offline pipeline check, no API key needed
python main.py --k 5 --votes 5    # explicit paper defaults
python main.py --model llama-3.1-8b-instant   # swap models if needed
```

## Exact correspondence to the paper's Section 4.2 setup

> "We build a ToT with depth 2 (and only 1 intermediate thought
> step) — the LM first generates k = 5 plans and votes for the best
> one, then similarly generates k = 5 passages based on the best plan
> then votes for the best one. Here the breadth limit b = 1... A
> simple zero-shot vote prompt... is used to sample 5 votes at both
> steps."

| Paper element | Where it is in this code |
|---|---|
| Thought decomposition: depth-1 thought = a writing plan, depth-2 thought = a full passage | `tree.py` (`Node.kind` is `"plan"` or `"passage"`) |
| Thought generator, **sample** strategy: k i.i.d. samples from a CoT-style prompt | `generator.py` — `sample_plans` / `sample_passages`, each making `k` **independent** LLM calls (not one batched "propose" call) |
| State evaluator, **vote** strategy: LM compares all k candidates and votes for one, sampled `n_votes` times, majority wins | `evaluator.py` — `VoteEvaluator.vote()`, tallies `n_votes` independent vote calls |
| Search algorithm: BFS (Algorithm 1) with `T=2` steps and `b=1` | `search.py` — `tree_of_thoughts_creative_writing()`, hard-coded to exactly this 2-step, breadth-1 shape rather than a generic beam search, because that's what the paper specifies for this task |
| Sampling temperature 0.7 for diversity across i.i.d. samples | `llm_client.py` — `LLMClient(temperature=0.7)` default |
| Automatic coherency scoring (paper's own evaluation method, 5 samples averaged) | `scoring.py` — kept deliberately separate from the search loop; it's how the *paper* reports results, not part of ToT's own pruning mechanism |

## Why "sample" + "vote" here, and not "propose" + "value" (used in my earlier Game-of-24-style draft)

The paper is explicit that the choice of generator/evaluator strategy
depends on task properties (Section 3):

- **Sample**, not propose, because the thought space here (a paragraph
  of creative prose) is "rich" — proposing several distinct candidates
  in one prompt/context risks near-duplicates, whereas independent
  i.i.d. samples naturally diverge in framing, tone, and structure.
- **Vote**, not value, because coherency is much easier to judge
  comparatively ("which of these 5 passages flows best?") than to
  score in isolation on an absolute 1–10 scale — the paper says value
  scoring is preferred when success is easy to verify directly (e.g.
  "can these numbers reach 24?"), which doesn't apply to prose quality.

## Where's the pruning demonstration?

Run `python main.py` (or `--mock` to see it immediately without a
key). After Step 1's vote tally you'll see something like:

```
Vote tally (plan): {4: 4, 5: 1}
PRUNED          votes=0  Plan 1
PRUNED          votes=0  Plan 2
PRUNED          votes=0  Plan 3
KEPT (winner)   votes=4  Plan 4
PRUNED          votes=1  Plan 5
```

Four of the five sampled plans are discarded here, and — critically —
the winner is **not** candidate #1. `main.py` explicitly calls this
out: a linear/ReAct-style agent (implemented in `search.py` as
`linear_baseline`) only ever generates a single plan and a single
passage, with no comparison step at all. It would have committed to
whatever candidate #1 happened to be, regardless of how the other four
compared — exactly the branch that Step 1's vote here discarded. Step
2 repeats the same pattern one level deeper, on passages built only
from the surviving plan (the other 4 plans' passages are never even
generated — that's the "resources not wasted on pruned branches" part
of the assignment's minimum bar).

## Design choices worth knowing about for the video

- **True independent sampling, not batched generation.** `generator.py`
  makes `k` separate API calls per step rather than one call asking
  for `k` candidates at once. This matches the paper's `sample`
  strategy definition precisely (independent draws from the same
  distribution) and is a meaningful implementation detail, not just
  a style choice — batching would blur "sample" into something closer
  to "propose."
- **Vote tallying is literal majority, not weighted or averaged.**
  Matches `V(pθ,S)(s) = 1[s = s*]` from the paper exactly — a hard
  indicator on the vote-winner, not a soft aggregate score.
- **Coherency scoring is separate from the search loop.** It exists
  only so `main.py` can report a number for the final ToT vs. linear
  comparison, mirroring how the paper *evaluates* its results — it is
  not fed back into the tree search itself, which is driven purely by
  votes as the paper specifies.

## Files

- `data.py` — the 4 input sentences and task instruction text
- `tree.py` — `Node` dataclass (root / plan / passage)
- `llm_client.py` — real Groq API client (temperature=0.7, model llama-3.3-70b-versatile) + offline mock
- `generator.py` — thought generator, sample strategy
- `evaluator.py` — state evaluator, vote strategy
- `search.py` — the paper's exact 2-step, b=1 BFS + a linear baseline for comparison
- `scoring.py` — paper's own coherency-scoring metric, for reporting only
- `main.py` — CLI entry point
