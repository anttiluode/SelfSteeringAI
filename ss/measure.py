"""What gets measured on a continuation (always with the UNSTEERED model as the judge).

topic score   log p(label A) - log p(label B) when the model is asked "Is the passage mainly about X or Y?",
              averaged over both orders of X and Y (so a bias toward the first or second option cancels).
              > 0 means the continuation reads as A. "A wins" = score > 0.
ppl           mean negative log-likelihood (nats/token) of the continuation under the unsteered model, given
              everything before it. Steering that turns text into word salad shows up here.
blurt         share of the continuation's tokens that are frame words said verbatim. Steering the WORD rather than
              the TOPIC shows up here ("ocean ocean ocean" reads as ocean but is not writing about it).
rep3          share of the continuation's 3-grams that already occurred earlier in it (loops).
"""
import torch

from .model_io import build, enc
from .tasks import judge_prompt


@torch.no_grad()
def _lp_answer(model, ids, ans):
    dev = next(model.parameters()).device
    x = torch.tensor([ids + ans], device=dev)
    lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
    n = len(ids)
    return float(sum(lp[n - 1 + j, a] for j, a in enumerate(ans)))


@torch.no_grad()
def _lp_answers(model, ids, answers, pad):
    """Log p of each answer (list of token-id lists) after the prompt ids, in one right-padded batch."""
    dev = next(model.parameters()).device
    n, m = len(ids), max(len(x) for x in answers)
    X = torch.full((len(answers), n + m), pad, dtype=torch.long, device=dev)
    M = torch.zeros_like(X)
    for i, a in enumerate(answers):
        X[i, :n + len(a)] = torch.tensor(ids + a, device=dev)
        M[i, :n + len(a)] = 1
    lp = torch.log_softmax(model(input_ids=X, attention_mask=M, use_cache=False).logits.float(), -1)
    return [float(sum(lp[i, n - 1 + j, t] for j, t in enumerate(a))) for i, a in enumerate(answers)]


OTHER = "Something else"


def topic_hold(model, tok, text, label_a, labels):
    """v2's judge: does the passage read as A among ALL the test topics plus 'Something else'? Margin =
    log p(A) - max over the other options, averaged over the option list in forward and reversed order.
    > 0 means A is the judge's top choice. (v1's pairwise A-vs-B judge could not see the model drifting to a
    third topic, which is what it did after the squirrel.)"""
    from .tasks import judge_prompt_all
    opts = list(labels) + [OTHER]
    pad = getattr(tok, "pad_token_id", None)
    pad = pad if isinstance(pad, int) else 0
    tot = 0.0
    for order in (opts, opts[:-1][::-1] + [OTHER]):
        ids, _ = build(tok, judge_prompt_all(text, order))
        lp = dict(zip(order, _lp_answers(model, ids, [enc(tok, o) for o in order], pad)))
        tot += lp[label_a] - max(v for k, v in lp.items() if k != label_a)
    return tot / 2


def topic_score(model, tok, text, label_a, label_b):
    tot = 0.0
    for x, y in ((label_a, label_b), (label_b, label_a)):
        ids, _ = build(tok, judge_prompt(text, x, y))
        tot += _lp_answer(model, ids, enc(tok, label_a)) - _lp_answer(model, ids, enc(tok, label_b))
    return tot / 2


@torch.no_grad()
def ppl(model, prefix, cont):
    if not cont:
        return float("nan")
    dev = next(model.parameters()).device
    x = torch.tensor([prefix + cont], device=dev)
    lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
    n = len(prefix)
    return float(-sum(lp[n - 1 + j, t] for j, t in enumerate(cont)) / len(cont))


def blurt(tok, cont, words):
    if not cont:
        return float("nan")
    ws = {w.lower() for w in words}
    hit = sum(tok.decode([t]).strip().lower() in ws for t in cont)
    return hit / len(cont)


def rep3(cont):
    if len(cont) < 4:
        return float("nan")
    seen, rep = set(), 0
    grams = [tuple(cont[i:i + 3]) for i in range(len(cont) - 2)]
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)
