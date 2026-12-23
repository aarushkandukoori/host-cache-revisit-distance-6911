"""Toy illustration on synthetic data: a shared host-DRAM KV block cache.

This module builds a synthetic multi-session prompt trace and replays it
against a host cache that writes every missing complete block (a write-all
policy) and evicts the least recently used block when it is full. It is a
small model for intuition, not a model of any real engine or appliance.

It uses only the Python standard library, so all numbers are reproducible
from the fixed seed without any third-party packages.

Inspired by Zhang et al., "KV Revisit --- Write Less, Reuse More on
Multi-User Ascend Appliances" (arXiv:2612.36911). Every number below
(session counts, pause lengths, block counts, capacities) is the toy's own.
"""

import math
import random
from collections import OrderedDict

# All settings are the toy's own choices.
CONFIG = {
    "n_slots": 32,               # session slots running in parallel
    "sim_seconds": 7200.0,       # length of the synthetic trace
    "first_blocks": (4, 8),      # blocks in a session's first prompt (inclusive)
    "turn_blocks": (1, 5),       # blocks appended on each later turn (inclusive)
    "turns": (8, 30),            # turns per session before it ends
    "p_short_after_short": 0.8,  # stickiness of short pauses
    "p_short_after_long": 0.3,   # chance a long pause is followed by a short one
    "short_mean_s": 2.0,         # short pauses are exponential with this mean
    "long_median_s": 60.0,       # long pauses are lognormal with this median
    "long_sigma": 1.2,
    "restart_mean_s": 30.0,      # gap before a slot starts a new session
}


def make_trace(seed, cfg=CONFIG):
    """Return a time-sorted list of (time, session_id, prefix_blocks).

    Each session's pauses follow a two-state (short or long) Markov chain,
    so short pauses tend to follow short pauses. This stickiness is built
    into the toy on purpose. A session's prefix only grows over its turns.
    """
    rng = random.Random(seed)
    events = []
    sid = 0
    for _ in range(cfg["n_slots"]):
        t = rng.uniform(0.0, cfg["restart_mean_s"])
        while t < cfg["sim_seconds"]:
            sid += 1
            n_turns = rng.randint(cfg["turns"][0], cfg["turns"][1])
            length = rng.randint(cfg["first_blocks"][0], cfg["first_blocks"][1])
            long_state = False
            for k in range(n_turns):
                if k > 0:
                    length += rng.randint(cfg["turn_blocks"][0],
                                          cfg["turn_blocks"][1])
                events.append((float(t), sid, length))
                if long_state:
                    p_short = cfg["p_short_after_long"]
                else:
                    p_short = cfg["p_short_after_short"]
                long_state = rng.random() >= p_short
                if long_state:
                    t += rng.lognormvariate(math.log(cfg["long_median_s"]),
                                            cfg["long_sigma"])
                else:
                    t += rng.expovariate(1.0 / cfg["short_mean_s"])
                if t >= cfg["sim_seconds"]:
                    break
            t += rng.expovariate(1.0 / cfg["restart_mean_s"])
    events.sort()
    return events


def replay(events, capacity):
    """Replay a trace against a write-all, LRU host cache of `capacity` blocks.

    On each prompt the toy does three things.
    1. Look up the longest contiguous run of the session's previous prompt
       blocks, starting at block 0, that is still cached. That run is reused.
    2. Write every block of the new prompt that is missing (write-all).
    3. Touch the prompt's blocks from last to first, so block 0 is the most
       recently used. Tail blocks are then evicted first, which keeps cached
       prefixes contiguous.

    The revisit distance of a return is the number of prompt blocks that
    other sessions submitted during its pause, counted with repeats.
    Each written block remembers the class of the session that wrote it
    (first visit, last distance below capacity, or last distance above).
    """
    cache = OrderedDict()  # (sid, idx) -> [writer_class, was_read], first = LRU
    observed = 0           # running count of prompt blocks seen in the pool
    last = {}              # sid -> (observed after visit, prefix length, distance)
    dist, prev, reused, needed = [], [], [], []
    writes = {"first": 0, "below": 0, "above": 0}
    wasted = {"first": 0, "below": 0, "above": 0}

    for _, sid, length in events:
        d = None
        if sid in last:
            obs_after, old_len, d_prev = last[sid]
            d = observed - obs_after
            hit = 0
            while hit < old_len and (sid, hit) in cache:
                cache[(sid, hit)][1] = True  # this written copy was useful
                hit += 1
            dist.append(d)
            prev.append(d_prev)  # None when the previous visit was a first visit
            reused.append(hit)
            needed.append(old_len)

        if d is None:
            cls = "first"
        else:
            cls = "below" if d < capacity else "above"

        for i in range(length - 1, -1, -1):
            key = (sid, i)
            if key in cache:
                cache.move_to_end(key)
            else:
                cache[key] = [cls, False]
                writes[cls] += 1
                while len(cache) > capacity:
                    _, (wcls, was_read) = cache.popitem(last=False)
                    if not was_read:
                        wasted[wcls] += 1

        observed += length
        last[sid] = (observed, length, d)

    return {
        "dist": dist,
        "prev": prev,
        "reused": reused,
        "needed": needed,
        "writes": writes,
        "wasted": wasted,
    }


def _mean(xs):
    """Mean of a list, or NaN when it is empty."""
    return float(sum(xs)) / len(xs) if xs else float("nan")


def summarize(res, capacity):
    """Compute the toy's headline numbers for one capacity."""
    d, p = res["dist"], res["prev"]
    below = [x < capacity for x in d]
    full = [r == n for r, n in zip(res["reused"], res["needed"])]
    prev_below = [q is not None and q < capacity for q in p]
    prev_above = [q is not None and q >= capacity for q in p]
    w, x = res["writes"], res["wasted"]
    total_w = max(sum(w.values()), 1)
    return {
        "capacity": capacity,
        "n_returns": len(d),
        "reuse_frac": sum(res["reused"]) / max(sum(res["needed"]), 1),
        "full_hit_below": _mean([f for f, b in zip(full, below) if b]),
        "full_hit_above": _mean([f for f, b in zip(full, below) if not b]),
        "p_below_after_below": _mean([b for b, pb in zip(below, prev_below) if pb]),
        "p_below_after_above": _mean([b for b, pa in zip(below, prev_above) if pa]),
        "waste_frac": sum(x.values()) / total_w,
        "waste_frac_below": x["below"] / max(w["below"], 1),
        "waste_frac_above": x["above"] / max(w["above"], 1),
        "writes": int(sum(w.values())),
    }
