"""Inferencia de Kronos con memoria (caché): mismos cálculos que el original, sin repetir el contexto en cada paso."""
import sys
import numpy as np, torch, torch.nn.functional as F
from model.kronos import Kronos, KronosTokenizer, top_k_top_p_filtering

def _parte(m, x):
    b, n, _ = x.shape
    return x.view(b, n, m.n_heads, m.head_dim).transpose(1, 2)

def _gira(m, x, ini):
    t = torch.arange(ini, ini + x.shape[-2]).type_as(m.rotary.inv_freq)
    e = torch.einsum("i,j->ij", t, m.rotary.inv_freq); e = torch.cat((e, e), -1)
    return x * e.cos() + m.rotary._rotate_half(x) * e.sin()

def pasa(capas, x, mem=None):
    """Corre las capas; mem guarda llaves y valores ya calculados."""
    nueva = []
    for i, c in enumerate(capas):
        a, h = c.self_attn, c.norm1(x)
        ini = 0 if mem is None else mem[i][0].shape[-2]
        q, k, v = _gira(a, _parte(a, a.q_proj(h)), ini), _gira(a, _parte(a, a.k_proj(h)), ini), _parte(a, a.v_proj(h))
        if mem is not None:
            k, v = torch.cat((mem[i][0], k), 2), torch.cat((mem[i][1], v), 2)
        n, m = q.shape[-2], k.shape[-2]
        masc = None if n == 1 else torch.ones(n, m, dtype=torch.bool).tril(m - n)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=masc)
        x = x + a.out_proj(o.transpose(1, 2).reshape(x.shape))
        x = x + c.ffn(c.norm2(x)); nueva.append((k, v))
    return x, nueva

def _elige(l, T, top_k, top_p, gen):
    l = l / T
    if top_k > 0 or top_p < 1: l = top_k_top_p_filtering(l, top_k=top_k, top_p=top_p)
    return torch.multinomial(F.softmax(l, -1), 1, generator=gen)

def _mira(q, ck, cv, k, v):
    """Atención: el contexto se comparte entre trayectorias; lo generado es propio de cada una."""
    B, H, n, T, d = q.shape
    a = (q.reshape(B, H, n * T, d) @ ck.mT).view(B, H, n, T, -1)
    if k is None:
        return (F.softmax(a / d ** .5, -1).view(B, H, n * T, -1) @ cv).view(q.shape)
    p = q @ k.mT
    if T > 1:
        p = p.masked_fill(~torch.ones(T, k.shape[-2], dtype=torch.bool).tril(k.shape[-2] - T), -torch.inf)
    w = F.softmax(torch.cat((a, p), -1) / d ** .5, -1); L = ck.shape[-2]
    return (w[..., :L].reshape(B, H, n * T, L) @ cv).view(q.shape) + w[..., L:] @ v


def _sigue(capas, x, ctx, mem=None):
    """x: (series, trayectorias, pasos, dim). ctx: llaves y valores del contexto. mem: lo ya generado."""
    B, n, T, D = x.shape; nueva = []
    for i, c in enumerate(capas):
        a, h = c.self_attn, c.norm1(x)
        ini = ctx[i][0].shape[-2] + (0 if mem is None else mem[i][0].shape[-2])
        f = lambda t: t.view(B, n, T, a.n_heads, a.head_dim).permute(0, 3, 1, 2, 4)
        q, k, v = _gira(a, f(a.q_proj(h)), ini), _gira(a, f(a.k_proj(h)), ini), f(a.v_proj(h))
        if mem is not None:
            k, v = torch.cat((mem[i][0], k), 3), torch.cat((mem[i][1], v), 3)
        x = x + a.out_proj(_mira(q, *ctx[i], k, v).permute(0, 2, 3, 1, 4).reshape(B, n, T, D))
        x = x + c.ffn(c.norm2(x)); nueva.append((k, v))
    return x, nueva


@torch.no_grad()
def caminos(tok, mod, x, xs, ys, pasos, n=10, T=.6, top_k=0, top_p=.9, gen=None):
    """x: (series, contexto, 6) ya normalizado. Devuelve (series, n, pasos, 6)."""
    x = torch.clip(x, -5, 5); B, L, _ = x.shape
    s1, s2 = tok.encode(x, half=True)
    h, ctx = pasa(mod.transformer, mod.embedding([s1, s2]) + mod.time_emb(xs)); h = mod.norm(h)
    ca = mod.dep_layer.cross_attn; D = h.shape[-1]
    f = lambda t: t.view(B, n, 1, ca.n_heads, ca.head_dim).permute(0, 3, 1, 2, 4)
    ck, cv, pk, pv = _parte(ca, ca.k_proj(h)), _parte(ca, ca.v_proj(h)), None, None
    h, te, mem, G1, G2 = h[:, -1:, None].expand(B, n, 1, D), mod.time_emb(ys), None, [], []
    for i in range(pasos):
        a = _elige(mod.head(h).reshape(B * n, -1), T, top_k, top_p, gen)
        o = _mira(f(ca.q_proj(mod.embedding.emb_s1(a))), ck, cv, pk, pv).permute(0, 2, 3, 1, 4).reshape(B, n, 1, D)
        b = _elige(mod.head.cond_forward(mod.dep_layer.norm(h + ca.out_proj(o))).reshape(B * n, -1), T, top_k, top_p, gen)
        G1.append(a); G2.append(b)
        if i < pasos - 1:
            h, mem = _sigue(mod.transformer, mod.embedding([a, b]).view(B, n, 1, D) + te[:, None, i:i + 1], ctx, mem); h = mod.norm(h)
            k, v = f(ca.k_proj(h)), f(ca.v_proj(h))
            pk, pv = (k, v) if pk is None else (torch.cat((pk, k), 3), torch.cat((pv, v), 3))
    z = lambda s: tok.post_quant_embed(tok.indices_to_bits(s, True))
    _, md = pasa(tok.decoder, z([s1, s2]))
    y, _ = _sigue(tok.decoder, z([torch.cat(G1, 1), torch.cat(G2, 1)]).view(B, n, pasos, -1), md)
    return tok.head(y)


def carga(dir_pesos, cual="small"):
    t = "Kronos-Tokenizer-2k" if cual == "mini" else "Kronos-Tokenizer-base"
    return KronosTokenizer.from_pretrained(f"{dir_pesos}/{t}").eval(), Kronos.from_pretrained(f"{dir_pesos}/Kronos-{cual}").eval()
