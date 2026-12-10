import math
from typing import Any, Dict, List


MAX_ORDER = 8
# Reserve headroom for unseen characters (all printable ASCII + unseen fallback)
FALLBACK_VOCAB_SIZE = 256


class ContextTrie:
    """
    Compact flat-dict variable-order n-gram table up to MAX_ORDER.
    Maps context_str -> [total_count, {char: count}]
    """
    __slots__ = ("table", "max_order")

    def __init__(self, max_order: int = MAX_ORDER):
        self.table: Dict[str, List[Any]] = {}
        self.max_order = max_order

    def update_sequence(self, text: str) -> None:
        table = self.table
        max_order = self.max_order
        n = len(text)
        for i in range(n):
            ch = text[i]
            start_min = max(0, i - max_order)
            for start in range(start_min, i + 1):
                ctx = text[start:i]
                node = table.get(ctx)
                if node is None:
                    table[ctx] = [1, {ch: 1}]
                else:
                    node[0] += 1
                    counts = node[1]
                    counts[ch] = counts.get(ch, 0) + 1

    def update_char(self, seq: str, idx: int) -> None:
        """Incrementally add seq[idx] given context seq[:idx] (strictly causal)."""
        table = self.table
        ch = seq[idx]
        start_min = max(0, idx - self.max_order)
        for start in range(start_min, idx + 1):
            ctx = seq[start:idx]
            node = table.get(ctx)
            if node is None:
                table[ctx] = [1, {ch: 1}]
            else:
                node[0] += 1
                counts = node[1]
                counts[ch] = counts.get(ch, 0) + 1

    def prob(self, ctx: str, ch: str, base_prob: float) -> float:
        """
        Interpolated PPM-D probability of `ch` given `ctx` (length <= max_order).
        Recursively backs off from longest matching context down to `base_prob`.
        """
        p = base_prob
        table = self.table
        # Evaluate from shortest context (0) up to longest available context
        for start in range(len(ctx), -1, -1):
            sub_ctx = ctx[start:]
            node = table.get(sub_ctx)
            if node is not None:
                total = node[0]
                counts = node[1]
                unique = len(counts)
                c = counts.get(ch, 0)
                # PPM-D discount: 0.5 per distinct continuation
                esc = (0.5 * unique) / total
                hit = (c - 0.5) / total if c > 0 else 0.0
                p = hit + esc * p
        return p


def train(text: str) -> Dict[str, Any]:
    """
    Build a depth-8 interpolated PPM-D language model over the training text.
    Runs in ~2s for 1,000,000 characters on CPU.
    """
    static_trie = ContextTrie(max_order=MAX_ORDER)
    static_trie.update_sequence(text)

    vocab_size = max(FALLBACK_VOCAB_SIZE, len(set(text)) + 16)
    return {
        "trie": static_trie,
        "vocab_size": vocab_size,
        "max_order": MAX_ORDER,
    }


def logprob(model: Dict[str, Any], seq: str) -> List[float]:
    """
    Compute causal natural-log probabilities log p(seq[i] | seq[:i]) for all i.
    Combines the trained static PPM-D model with a causal online cache model
    that adapts to repeated story names/motifs within each 2,048-char segment.
    """
    static_trie: ContextTrie = model["trie"]
    vocab_size: int = model["vocab_size"]
    max_order: int = model["max_order"]

    # Dynamic cache trie starts empty for every independent segment
    cache_trie = ContextTrie(max_order=max_order)
    base_prob = 1.0 / vocab_size

    n = len(seq)
    out = [0.0] * n

    for i in range(n):
        ch = seq[i]
        ctx_start = max(0, i - max_order)
        ctx = seq[ctx_start:i]

        # 1. Static corpus prediction
        p_static = static_trie.prob(ctx, ch, base_prob)

        # 2. Causal online cache prediction (learns local names like "Lily" or "Max")
        if i > 0:
            p_cache = cache_trie.prob(ctx, ch, base_prob)
            # Ramp cache weight smoothly as context accumulates within the segment
            cache_weight = min(0.28, i / 600.0)
            p = (1.0 - cache_weight) * p_static + cache_weight * p_cache
        else:
            p = p_static

        # Guard against floating-point edge cases so log(p) is strictly finite and <= 0.0
        if p <= 0.0:
            p = 1e-12
        elif p > 1.0:
            p = 1.0

        out[i] = math.log(p)

        # 3. Update causal cache AFTER scoring position i
        cache_trie.update_char(seq, i)

    return out