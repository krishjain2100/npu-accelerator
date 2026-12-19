"""Batched NumPy version of the integer BERT/GPT models, for scoring thousands of inputs.

Same arithmetic as compute_encoder_golden / compute_decoder_layer_golden in
submission/*/Python/model.py; score_accuracy.py compares the two before using it.
Products use float64 matrix multiplication, which is exact below 2**53.
"""
import numpy as np

BERT = dict(proj=(35, 14), wo=(35, 14), fc1=(39, 14), fc2=(35, 14))
GPT = dict(proj=(1, 5), wo=(1, 5), fc1=(1, 5), fc2=(1, 5))


def matmul(a, b):
    return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def requant(x, mult, shift):
    return np.clip((x * mult + (1 << (shift - 1))) >> shift, -128, 127)


def layernorm(x, gamma, beta, model):
    d = x.shape[-1]
    diff = x - np.trunc(x.sum(-1, keepdims=True) / d).astype(np.int64)
    var = np.trunc((diff * diff).sum(-1, keepdims=True) / d).astype(np.int64)
    shift = np.where(var < 1024, 0, np.where(var >> 2 < 1024, 1, 2))
    index = np.minimum(var >> (2 * shift), 1023)
    rsqrt = np.array([model.rsqrt_q88(v) for v in range(1024)])[index]
    return requant(((diff * rsqrt) >> shift) * gamma + beta, 1, 8)


def softmax(scores, model, causal):
    t = scores.shape[-1]
    mask = np.tril(np.ones((t, t), bool)) if causal else np.ones((t, t), bool)
    top = np.where(mask, scores, np.iinfo(np.int64).min).max(-1, keepdims=True)
    table = np.array([model.exp_lut(v) for v in range(256)])
    exp = np.where(mask, table[np.clip(top - scores, 0, 255)], 0)
    return requant((exp << 15) // exp.sum(-1, keepdims=True), 127, 15)


def forward(tokens, q, model, bert):
    """tokens [batch, 32] -> final hidden state [batch, 32, 64]."""
    s = BERT if bert else GPT
    a = {k: np.asarray(v, np.int64) for k, v in q.items()}
    x = np.clip(a['token_embed'][np.asarray(tokens)] + a['pos_embed'], -128, 127)
    x = layernorm(x, a['embed_ln_gamma'], a['embed_ln_beta'], model)
    for i in range(2):
        heads = []
        for h in range(4):
            query, key, value = (requant(matmul(x, a[w][i][h]), *s['proj']) for w in ('Wq', 'Wk', 'Wv'))
            attention = softmax(matmul(query, key.swapaxes(1, 2)) >> 7, model, not bert)
            heads.append(requant(matmul(attention, value), 1, 7))
        attended = requant(matmul(np.concatenate(heads, -1), a['Wo'][i]), *s['wo'])
        mid = layernorm(np.clip(x + attended, -128, 127), a['ln1_gamma'][i], a['ln1_beta'][i], model)
        hidden = np.maximum(requant(matmul(mid, a['W1'][i]) + a['b1'][i], *s['fc1']), 0)
        ffn = requant(matmul(hidden, a['W2'][i]) + a['b2'][i], *s['fc2'])
        x = layernorm(np.clip(mid + ffn, -128, 127), a['ln2_gamma'][i], a['ln2_beta'][i], model)
    return x
