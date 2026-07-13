# railo-hdc ⟐ system = model

A knowledge model that is **not a neural network**. The whole substrate is encoded as hyperdimensional
vectors (VSA / Kanerva HDC) — no weights, no gradients, no training loop. The model *is* the encoded system.

It does things a transformer structurally cannot, on a CPU, in milliseconds:

- **One-shot learning.** Add a fact with a single bind+bundle. Instant, no retraining, no gradient. The
  model updates the moment it learns — verified: a new concept is queryable immediately after `learn()`.
- **Semantic retrieval by vector algebra.** Encode a query as a hypervector, recall by cosine over the item
  memory. No index build, no embedding model call — the atoms *are* the representation.
- **Structured analogy.** `A:B :: C:?` solved by unbinding a shared relation (Kanerva's "dollar of Mexico"),
  not by attention. Correct answer by pure arithmetic.
- **Holographic signature.** The entire system superposes into one fixed-dim register; probing it with a
  high-redundancy concept surfaces it above noise.

## What it is honest about

This is not a benchmark-beating chat model and does not claim to be. It is a **different computing paradigm**
whose advantages are *structural*: instant no-training updates, fully transparent vectors (no black box),
robustness to noise, and content = compute. Single-vector recall is **capacity-bounded** — hundreds of
sparse items recover cleanly from one register; thousands need higher dimension or item memory (which the
model uses for retrieval). That's physics, stated plainly. σ = declared − realized.

## Run it (no GPU, no downloads)

```bash
pip install numpy
python3 railo_hdc_model.py
# → 995 substrate items encoded · one-shot learning · semantic query · structured analogy, all live
```

## Why it matters

Transformers freeze at training time and cannot know they are right. A holographic model **learns in one
shot** and keeps knowledge and reasoning in the *same* transparent vectors — the intelligence is in the
substrate, and the substrate is inspectable. Fused in front of a neural model, HDC is the fast, updatable,
auditable memory the neural net lacks. Legacy deep learning does not build this.
