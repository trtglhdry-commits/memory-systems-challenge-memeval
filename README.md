[![u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/trtglhdry-commits/memory-systems-challenge-memeval/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/trtglhdry-commits/memory-systems-challenge-memeval/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

# Memory Systems Challenge — memeval retrieval

`main.py` (Python 3.13, stdlib only) is a memory retrieval system for the
memeval PMB suite. It reads one case (`{"events": [...], "request": {...}}`)
from `/input/<id>.in` and writes a ranked JSON array of up to 10 event ids
to `/output/<id>.out`, or `[]` when no event supports the query.

How it works, in three layers:

1. **Eligibility filter — the gold rule.** An event can only be evidence
   when it is the asking user's own, not superseded or archived, not
   resolved, not an open question, not pinned, not `user:universal` in
   scope, and sharing a domain with the query's scope (an event with no
   scope attribute is in every scope). Pinned facts, superseded beliefs,
   other users' beliefs and out-of-scope beliefs are never returned.
2. **BM25 ranking over eligible events only** (k1=1.2, b=0.75), over
   stemmed tokens from event content plus canonical names and aliases
   (name/alias tokens count double). Query tokens with no exact match get
   a half-weight fuzzy match: edit distance 1 (typos such as
   "typsecript") or a shared prefix (truncations such as "mongod").
3. **Empty-result gate.** When the best eligible score is below a
   calibrated threshold the answer is `[]` — a lexical near-miss must not
   be answered. Blank queries always answer `[]`. One narrow fallback:
   when nothing scores at all but the query asks for a city / where the
   user lives, the eligible turn holding a capitalized place name is the
   answer.

Deterministic, no network, no per-case state; runs in well under the
0.9 s per-case cap (Python startup dominates).

## Dev-set result

65/77 public cases pass with the house checker (40/44 cases with
evidence, 25/33 without) — against the house baselines' hidden-suite
calibration of bm25 65, recent 25, null 27 out of 100.
