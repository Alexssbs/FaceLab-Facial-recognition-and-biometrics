"""Muestreo reproducible: pares, tripletas, separación consulta/referencia y galerías."""
from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import combinations

from adapters.datasets.base import ImageRecord


def _by_identity(records: list[ImageRecord]) -> dict[str, list[ImageRecord]]:
    d: dict[str, list[ImageRecord]] = {}
    for r in records:
        d.setdefault(r.identity or r.label, []).append(r)
    return d


def make_pairs(records: list[ImageRecord], n_pos: int = 200, n_neg: int = 200,
               seed: int = 42) -> list[tuple[ImageRecord, ImageRecord, int]]:
    """Pares (a, b, 1=misma identidad / 0=distinta). Sin autopares ni duplicados no ordenados."""
    rng = random.Random(seed)
    ids = _by_identity(records)
    pos_all = [(a, b) for v in ids.values() for a, b in combinations(sorted(v, key=lambda r: r.image_id), 2)]
    pos = rng.sample(pos_all, min(n_pos, len(pos_all)))
    names = sorted(ids)
    neg, seen = [], set()
    max_neg = sum(len(ids[a]) * len(ids[b]) for a, b in combinations(names, 2))
    target = min(n_neg, max_neg)
    while len(neg) < target:
        ia, ib = rng.sample(names, 2) if len(names) > 1 else (None, None)
        if ia is None:
            break
        a, b = rng.choice(ids[ia]), rng.choice(ids[ib])
        key = tuple(sorted((a.image_id, b.image_id)))
        if key in seen:
            continue
        seen.add(key)
        neg.append((a, b))
    out = [(a, b, 1) for a, b in pos] + [(a, b, 0) for a, b in neg]
    rng.shuffle(out)
    return out


def make_triplets(records: list[ImageRecord], n: int = 200, seed: int = 42
                  ) -> list[tuple[ImageRecord, ImageRecord, ImageRecord]]:
    """Tripletas (anchor, positive, negative) válidas y distintas."""
    rng = random.Random(seed)
    ids = {k: v for k, v in _by_identity(records).items() if len(v) >= 2}
    all_ids = sorted(_by_identity(records))
    if len(ids) < 1 or len(all_ids) < 2:
        return []
    by_id = _by_identity(records)
    out, seen, attempts = [], set(), 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        ia = rng.choice(sorted(ids))
        a, p = rng.sample(by_id[ia], 2)
        ib = rng.choice([i for i in all_ids if i != ia])
        neg = rng.choice(by_id[ib])
        key = (a.image_id, p.image_id, neg.image_id)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, p, neg))
    return out


def split_query_reference(records: list[ImageRecord], seed: int = 42
                          ) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Una imagen de consulta por identidad; el resto son referencias."""
    rng = random.Random(seed)
    queries, refs = [], []
    for ident, imgs in sorted(_by_identity(records).items()):
        imgs = sorted(imgs, key=lambda r: r.image_id)
        q = rng.choice(imgs)
        queries.append(q)
        refs.extend(r for r in imgs if r is not q)
    return queries, refs


@dataclass
class Gallery:
    items: list[ImageRecord]
    n_embeddings: int
    n_identities: int
    has_true_identity: bool


def build_gallery(refs: list[ImageRecord], query: ImageRecord, size: int, seed: int = 42,
                  ensure_true_identity: bool = True) -> Gallery:
    """Galería de `size` embeddings que nunca contiene la imagen de consulta.

    Si `ensure_true_identity`, incluye al menos una referencia de la identidad de la consulta
    (identificación de conjunto cerrado). Registra nº de embeddings y nº de identidades.
    """
    rng = random.Random(f"{seed}:{query.image_id}:{size}")
    pool = [r for r in refs if r.image_id != query.image_id]
    chosen: list[ImageRecord] = []
    if ensure_true_identity:
        same = [r for r in pool if r.identity == query.identity]
        if same:
            chosen.append(rng.choice(same))
    rest = [r for r in pool if r not in chosen]
    rng.shuffle(rest)
    chosen += rest[:max(0, min(size, len(pool)) - len(chosen))]
    ids = {r.identity for r in chosen}
    return Gallery(chosen, len(chosen), len(ids), query.identity in ids)
