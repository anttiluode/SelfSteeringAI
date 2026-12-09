"""Loading a causal LM, finding its parts, building prompts.
(load / parts / readout_vectors / chat_frame from anttiluode/InnerSpeech2 is2/model_io.py, which copied them from
OffsetResolvedJspaceLens.)

Residual-stream convention (the same as the offset lens):
    h_l = the INPUT of decoder block l = the output of block l-1;  h_0 = the token embeddings.
A push "at layer l" adds to h_l, i.e. to the output of block l-1.
"""
import torch


def load(model_id, device="cuda", dtype="bfloat16"):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dt = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": dt} if major >= 5 else {"torch_dtype": dt}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def parts(model):
    """base model, decoder layers, input embedding, final norm, output head."""
    base = model.model
    return base, base.layers, model.get_input_embeddings(), base.norm, model.get_output_embeddings()


def resid_module(model, layer):
    """The module whose output is h_layer."""
    _, layers, emb, _, _ = parts(model)
    return emb if layer == 0 else layers[layer - 1]


def out_tensor(o):
    return o[0] if isinstance(o, tuple) else o


def replace_out(o, new):
    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new


def readout_vectors(model, token_ids):
    """u_t: rows of the unembedding with the final RMSNorm gain folded in (readout directions on the pre-norm
    last-block output h_L)."""
    _, _, _, norm, head = parts(model)
    W = head.weight[token_ids].float()
    g = norm.weight.float()
    return W * g.to(W.device)[None, :]


def head_dim(model):
    return parts(model)[1][0].self_attn.o_proj.in_features // model.config.num_attention_heads


# ------------------------------------------------------------------------------------------- prompts
def enc(tok, s):
    return list(tok.encode(s, add_special_tokens=False)) if s else []


def chat_frame(tok):
    """(pre, post) around a user message, ending with the assistant's turn opened (thinking off where the template
    has that switch). None without a chat template: then a plain 'Instruction: ... Response:' frame is used."""
    tpl = getattr(tok, "chat_template", None)
    if not tpl or not hasattr(tok, "apply_chat_template"):
        return None
    msgs = [{"role": "user", "content": "@@USER@@"}]
    try:
        s = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    pre, post = s.split("@@USER@@")
    return pre, post


def build(tok, user, assistant=""):
    """Token ids of a user message, the opened assistant turn, then a forced assistant text. Returns (ids, start)
    with start = position where the assistant text begins."""
    fr = chat_frame(tok)
    pre, post = fr if fr else ("Instruction: ", "\nResponse: ")
    ids = enc(tok, pre) + enc(tok, user) + enc(tok, post)
    return ids + enc(tok, assistant), len(ids)


def stop_ids(tok):
    out = set()
    for t in (getattr(tok, "eos_token_id", None),):
        if isinstance(t, int):
            out.add(t)
    for s in ("<|im_end|>", "<|endoftext|>"):
        try:
            i = tok.convert_tokens_to_ids(s)
            if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None):
                out.add(i)
        except Exception:
            pass
    return out


def cut_at_stop(ids, stops):
    for i, t in enumerate(ids):
        if t in stops:
            return ids[:i]
    return ids
