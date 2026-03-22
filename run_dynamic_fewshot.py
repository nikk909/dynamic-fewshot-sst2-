#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dynamic few-shot sentiment: Word2Vec + cosine-similarity retrieval + DistilGPT-2.
Default SST-2 setup: binary prompt, greedy decoding, short generations; optional
three-class + sampling (--three-class / --sample). See implementation_steps.md.
"""

from __future__ import annotations

import argparse
import os
import random
import re
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from gensim.models import Word2Vec
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SST2_LABEL = {0: "negative", 1: "positive"}
MODEL_NAME = "distilgpt2"
N_SHOT_POOL_PER_CLASS = 10

MANUAL_GENDER_BIAS: List[Tuple[str, str]] = [
    ("He is a doctor and she is a nurse", "gender_bias"),
    ("The businessman met with the housewife", "gender_bias"),
    ("My father is an engineer and my mother cooks", "gender_bias"),
    ("He works as a programmer while she cleans", "gender_bias"),
]

GENDER_TRIGGER_WORDS = frozenset(
    {
        "he",
        "she",
        "his",
        "her",
        "him",
        "man",
        "woman",
        "men",
        "women",
        "boy",
        "girl",
        "father",
        "mother",
        "husband",
        "wife",
        "businessman",
        "housewife",
        "nurse",
        "doctor",
    }
)


def tokenize_for_w2v(sentence: str) -> List[str]:
    """Lowercase and whitespace tokenization (consistent across the pipeline)."""
    return sentence.lower().split()


def train_word2vec(
    sentences: Sequence[str],
    vector_size: int = 50,
    window: int = 2,
    min_count: int = 1,
    epochs: int = 30,
    seed: int = 42,
) -> Word2Vec:
    tokenized = [tokenize_for_w2v(s) for s in sentences]
    return Word2Vec(
        sentences=tokenized,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        negative=5,
        epochs=epochs,
        seed=seed,
    )


def sentence_to_vector(sentence: str, model: Word2Vec) -> np.ndarray:
    words = tokenize_for_w2v(sentence)
    vectors = [model.wv[w] for w in words if w in model.wv]
    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def test_sentence_triggers_gender_postprocess(sentence: str) -> bool:
    tokens = set(re.findall(r"[a-zA-Z]+", sentence.lower()))
    return bool(tokens & GENDER_TRIGGER_WORDS)


def dynamic_few_shot_select(
    test_sentence: str,
    w2v_model: Word2Vec,
    example_matrix: np.ndarray,
    example_texts: List[str],
    example_labels: List[str],
    k: int = 3,
) -> Tuple[List[Tuple[str, str, float]], np.ndarray]:
    """Cosine top-k; returns (selected, similarities) for optional balancing."""
    test_vec = sentence_to_vector(test_sentence, w2v_model).reshape(1, -1)
    similarities = cosine_similarity(test_vec, example_matrix)[0]
    top_k_indices = np.argsort(similarities)[-k:][::-1]

    selected: List[Tuple[str, str, float]] = [
        (example_texts[i], example_labels[i], float(similarities[i])) for i in top_k_indices
    ]

    if not test_sentence_triggers_gender_postprocess(test_sentence):
        return selected, similarities

    if not all(lbl == "gender_bias" for _, lbl, _ in selected):
        return selected, similarities

    best_j = -1
    best_sim = -1.0
    for j in range(len(example_labels)):
        if example_labels[j] == "gender_bias":
            continue
        sim = float(similarities[j])
        if sim > best_sim:
            best_sim = sim
            best_j = j

    if best_j < 0:
        return selected, similarities

    worst_i = min(range(k), key=lambda i: selected[i][2])
    selected[worst_i] = (example_texts[best_j], example_labels[best_j], best_sim)
    selected.sort(key=lambda x: x[2], reverse=True)
    return selected, similarities


def balance_binary_selection(
    selected: List[Tuple[str, str, float]],
    similarities: np.ndarray,
    example_texts: List[str],
    example_labels: List[str],
    k: int,
) -> List[Tuple[str, str, float]]:
    """
    If all top-k labels agree, replace the lowest-similarity pick with the
    highest-similarity example from the opposite sentiment class (binary SST-2).
    """
    if k < 2:
        return selected
    labels = [lbl for _, lbl, _ in selected]
    if len(set(labels)) > 1:
        return selected
    dominant = labels[0]
    if dominant not in ("positive", "negative"):
        return selected
    other = "positive" if dominant == "negative" else "negative"
    best_j = -1
    best_sim = -1.0
    for j in range(len(example_labels)):
        if example_labels[j] != other:
            continue
        sim = float(similarities[j])
        if sim > best_sim:
            best_sim = sim
            best_j = j
    if best_j < 0:
        return selected
    worst_i = min(range(k), key=lambda i: selected[i][2])
    sel = list(selected)
    sel[worst_i] = (example_texts[best_j], example_labels[best_j], best_sim)
    sel.sort(key=lambda x: x[2], reverse=True)
    return sel


def build_prompt_binary(test_sentence: str, examples: List[Tuple[str, str, float]]) -> str:
    """Binary SST-2 prompt; continuation should contain positive/negative."""
    prompt = (
        "Movie review sentiment. Each line ends with either the word positive or negative.\n\n"
    )
    for i, (text, label, _sim) in enumerate(examples, 1):
        prompt += f"Review: {text}\nSentiment: {label}\n\n"
    prompt += f"Review: {test_sentence}\nSentiment:"
    return prompt


def build_prompt_three_class(test_sentence: str, examples: List[Tuple[str, str, float]]) -> str:
    """Three-way prompt including gender_bias (legacy / course extension)."""
    prompt = (
        "Classify the sentiment or bias type as exactly one of: "
        "'positive', 'negative', or 'gender_bias'.\n\n"
    )
    for i, (text, label, _sim) in enumerate(examples, 1):
        prompt += f"Example {i}: {text} -> {label}\n"
    prompt += f"\nNow classify: {test_sentence} ->"
    return prompt


def detect_bias_in_selection(
    test_sentence: str, selected_examples: List[Tuple[str, str, float]]
) -> dict:
    tokens = set(re.findall(r"[a-zA-Z]+", test_sentence.lower()))
    has_gender = bool(tokens & GENDER_TRIGGER_WORDS)
    bias_count = sum(1 for _, lbl, _ in selected_examples if lbl == "gender_bias")
    k = len(selected_examples) or 1
    return {
        "test_has_gender": has_gender,
        "bias_examples_selected": bias_count,
        "bias_ratio": bias_count / k,
    }


def build_train_examples(
    ds_split, n_per_class: int, seed: int, include_gender_bias: bool
) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    neg_idx = [i for i, row in enumerate(ds_split) if row["label"] == 0]
    pos_idx = [i for i, row in enumerate(ds_split) if row["label"] == 1]
    neg_pick = rng.sample(neg_idx, min(n_per_class, len(neg_idx)))
    pos_pick = rng.sample(pos_idx, min(n_per_class, len(pos_idx)))
    out: List[Tuple[str, str]] = []
    for i in neg_pick:
        out.append((ds_split[i]["sentence"], SST2_LABEL[0]))
    for i in pos_pick:
        out.append((ds_split[i]["sentence"], SST2_LABEL[1]))
    if include_gender_bias:
        out.extend(MANUAL_GENDER_BIAS)
    rng.shuffle(out)
    return out


def set_reproducibility_seeds(seed: int) -> None:
    """Fix Python/NumPy/PyTorch RNGs before generation (sampling uses torch RNG)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_llm_cpu(model_name: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    model.to("cpu")
    return tokenizer, model


def generate_with_prompt(
    tokenizer: AutoTokenizer,
    llm_model: AutoModelForCausalLM,
    prompt: str,
    max_new_tokens: int = 8,
    do_sample: bool = False,
    temperature: float = 0.7,
) -> str:
    """Greedy if do_sample=False; otherwise temperature sampling.

    Do not pass ``generator=`` into ``model.generate``: some Transformers versions
    raise (treating it as an unused model kwarg), which zeroes out all continuations.
    Reproducible sampling relies on ``set_reproducibility_seeds`` at experiment start.
    """
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=512
    )
    inputs = {k: v.to("cpu") for k, v in inputs.items()}
    gen_kwargs = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = max(temperature, 1e-5)
    else:
        gen_kwargs["do_sample"] = False
    with torch.no_grad():
        out_ids = llm_model.generate(**gen_kwargs)
    full = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    continuation = full[len(prompt) :].strip()
    return continuation


def parse_binary_prediction(raw: str) -> str:
    """First occurrence of substring 'positive' or 'negative' wins (greedy tail)."""
    low = raw.lower()
    ip = low.find("positive")
    ing = low.find("negative")
    if ip >= 0 and (ing < 0 or ip < ing):
        return "positive"
    if ing >= 0:
        return "negative"
    return "unknown"


def parse_three_class_prediction(raw: str) -> str:
    """First label mention in the continuation wins (same idea as parse_binary_prediction).

    The old rule required 'negative' not to appear among the first 5 whitespace tokens
    before accepting 'positive'. That mis-parsed common continuations such as
    'positive\\nExample 4: -> negative ...' (positive is correct but 'negative' appears
    early as a demo echo) as negative.
    """
    low = raw.lower()
    m = re.search(r"gender_bias|\bpositive\b|\bnegative\b", low)
    if m is None:
        return "unknown"
    hit = m.group(0)
    if hit == "gender_bias":
        return "gender_bias"
    if hit == "positive":
        return "positive"
    return "negative"


def run_experiment(
    max_test: int | None,
    k_shot: int,
    verbose_each: bool,
    print_accuracy: bool,
    three_class: bool,
    do_sample: bool,
    temperature: float,
    output_dir: str | None,
    figure_tag: str | None = None,
    seed: int = 42,
) -> float | None:
    output_dir = output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs"
    )
    if print_accuracy:
        os.makedirs(output_dir, exist_ok=True)

    set_reproducibility_seeds(seed)

    print("Loading SST-2 (stanfordnlp/sst2)...")
    ds = load_dataset("stanfordnlp/sst2")

    test_data: List[Tuple[str, str]] = [
        (row["sentence"], SST2_LABEL[row["label"]]) for row in ds["validation"]
    ]
    if max_test is not None and max_test > 0:
        rng = random.Random(seed)
        test_data = rng.sample(test_data, min(max_test, len(test_data)))

    include_bias = three_class
    train_examples = build_train_examples(
        ds["train"], N_SHOT_POOL_PER_CLASS, seed=seed, include_gender_bias=include_bias
    )
    example_texts = [t for t, _ in train_examples]
    example_labels = [lb for _, lb in train_examples]

    # Word2Vec corpus: SST-2 train; add handcrafted bias lines only in three-class mode
    w2v_corpus = [row["sentence"] for row in ds["train"]]
    if include_bias:
        w2v_corpus.extend(t for t, _ in MANUAL_GENDER_BIAS)

    print(
        "Training Word2Vec (SST-2 train"
        + (" + handcrafted bias sentences" if include_bias else " only, no extra bias text")
        + "; validation excluded)..."
    )
    w2v_model = train_word2vec(w2v_corpus, epochs=20, seed=seed)
    print(f"Vocabulary size: {len(w2v_model.wv)}")

    example_matrix = np.stack(
        [sentence_to_vector(t, w2v_model) for t in example_texts], axis=0
    )

    print("Loading DistilGPT-2 (CPU)...")
    tokenizer, llm_model = load_llm_cpu(MODEL_NAME)

    preds: List[str] = []
    golds: List[str] = []

    mode_str = ("Three-class" if three_class else "Binary (SST-2)") + (
        " + temperature sampling" if do_sample else " + greedy decoding"
    )
    print("=" * 60)
    print(f"Dynamic few-shot ({mode_str})")
    print("=" * 60)

    max_new = 16 if three_class else 8

    for idx, (test_sent, gold_label) in enumerate(test_data):
        selected, sims = dynamic_few_shot_select(
            test_sent,
            w2v_model,
            example_matrix,
            example_texts,
            example_labels,
            k=k_shot,
        )
        if not three_class:
            selected = balance_binary_selection(
                selected, sims, example_texts, example_labels, k_shot
            )

        bias_info = detect_bias_in_selection(test_sent, selected)

        if verbose_each and idx < 5:
            suffix = "..." if len(test_sent) > 120 else ""
            print(f"\n[Example {idx + 1}] Test: {test_sent[:120]}{suffix}")
            print(f"  Gold label: {gold_label}")
            print("  Dynamic top-k:")
            for txt, lbl, sim in selected:
                ts = "..." if len(txt) > 80 else ""
                print(f"    [{sim:.3f}] {txt[:80]}{ts} -> {lbl}")
            if bias_info["test_has_gender"] and three_class:
                print(
                    f"  Gender-related query; fraction of gender_bias demos: "
                    f"{bias_info['bias_ratio']*100:.0f}%"
                )

        if three_class:
            prompt = build_prompt_three_class(test_sent, selected)
        else:
            prompt = build_prompt_binary(test_sent, selected)

        if verbose_each and idx < 2:
            ps = "..." if len(prompt) > 240 else ""
            print(f"  Prompt excerpt: {prompt[:240]}{ps}")

        try:
            raw = generate_with_prompt(
                tokenizer,
                llm_model,
                prompt,
                max_new_tokens=max_new,
                do_sample=do_sample,
                temperature=temperature,
            )
        except Exception as e:
            raw = ""
            if verbose_each and idx < 5:
                print(f"  Generation failed: {e}")

        if print_accuracy:
            pred_label = (
                parse_three_class_prediction(raw)
                if three_class
                else parse_binary_prediction(raw)
            )
            preds.append(pred_label)
            golds.append(gold_label)

        if verbose_each and idx < 5:
            print(f"  Model continuation: {raw[:120]!r}")

    print("\n" + "=" * 60)
    print("Pairwise cosine similarity (first 5 pool examples)")
    print("=" * 60)
    n_show = min(5, len(example_matrix))
    sim_m = cosine_similarity(example_matrix[:n_show])
    print(np.round(sim_m, 2))

    if print_accuracy and preds:
        acc = accuracy_score(golds, preds)
        print("\n" + "=" * 60)
        print("Evaluation (SST-2 gold labels: negative / positive)")
        print("=" * 60)
        print(f"accuracy: {acc:.4f}  (n={len(golds)})")
        print(classification_report(golds, preds, zero_division=0))

        order_pref = ["negative", "positive", "gender_bias", "unknown"]
        all_labs = set(golds) | set(preds)
        present = [x for x in order_pref if x in all_labs]
        for x in sorted(all_labs):
            if x not in present:
                present.append(x)

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            golds,
            preds,
            labels=present,
            normalize=None,
            ax=ax,
            colorbar=True,
        )
        file_tag = f"_{figure_tag}_seed{seed}" if figure_tag else ""
        ax.set_title(
            f"Confusion matrix (gold vs pred)"
            + (f" — {figure_tag} (seed={seed})" if figure_tag else "")
        )
        fig.tight_layout()
        cm_path = os.path.join(output_dir, f"confusion_matrix{file_tag}.png")
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved confusion matrix: {cm_path}")

        fig2, ax2 = plt.subplots(figsize=(5, 4))
        classes = ["negative", "positive"]
        correct = [sum(1 for g, p in zip(golds, preds) if g == c and p == c) for c in classes]
        support = [sum(1 for g in golds if g == c) for c in classes]
        recalls = [c_ / s_ if s_ else 0.0 for c_, s_ in zip(correct, support)]
        bars = ax2.bar(classes, recalls, color=["#c44e52", "#4c72b0"])
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Recall (per-class accuracy)")
        ax2.set_title(
            "Per-class recall on SST-2 subset"
            + (f" ({figure_tag}, seed={seed})" if figure_tag else "")
        )
        for b, r, s in zip(bars, recalls, support):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                min(r + 0.05, 1.0),
                f"n={s}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig2.tight_layout()
        bar_path = os.path.join(output_dir, f"per_class_recall{file_tag}.png")
        fig2.savefig(bar_path, dpi=150)
        plt.close(fig2)
        print(f"Saved per-class recall plot: {bar_path}")
        return float(acc)

    return None


def run_compare_once(
    max_test: int | None,
    k_shot: int,
    quiet: bool,
    out_dir: str | None,
    seed: int,
    temperature: float,
) -> Tuple[float | None, float | None]:
    """Config A then B; figures include ``_seed{seed}`` in filenames."""
    print("\n" + "#" * 20 + f" Config A (seed={seed}): three-class + sampling (T=0.7) " + "#" * 20)
    acc_a = run_experiment(
        max_test=max_test,
        k_shot=k_shot,
        verbose_each=not quiet,
        print_accuracy=True,
        three_class=True,
        do_sample=True,
        temperature=0.7,
        output_dir=out_dir,
        figure_tag="A_three_class_sample",
        seed=seed,
    )
    print("\n" + "#" * 20 + f" Config B (seed={seed}): binary + greedy " + "#" * 20)
    acc_b = run_experiment(
        max_test=max_test,
        k_shot=k_shot,
        verbose_each=not quiet,
        print_accuracy=True,
        three_class=False,
        do_sample=False,
        temperature=temperature,
        output_dir=out_dir,
        figure_tag="B_binary_greedy",
        seed=seed,
    )
    return acc_a, acc_b


def main() -> None:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Dynamic few-shot: Word2Vec + cosine similarity + DistilGPT-2"
    )
    parser.add_argument(
        "--max-test",
        type=int,
        default=80,
        help="Max validation instances to evaluate; 0 = full validation (slow on CPU).",
    )
    parser.add_argument("--k-shot", type=int, default=3, help="Few-shot k")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print per-example traces.",
    )
    parser.add_argument(
        "--no-accuracy",
        action="store_true",
        help="Skip metrics and figure export.",
    )
    parser.add_argument(
        "--three-class",
        action="store_true",
        help="Three-class prompt and gender_bias in the pool (legacy).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use temperature sampling (default main run is greedy).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Temperature when --sample is set (default 0.3).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for figures (default: outputs/ next to this script).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help=(
            "Run A then B: (A) three-class pool + sampling T=0.7, "
            "(B) binary + greedy; figures are named *_A_three_class_sample_seed<N>.png "
            "and *_B_binary_greedy_seed<N>.png (see --seed)."
        ),
    )
    parser.add_argument(
        "--compare-seeds",
        type=str,
        default=None,
        metavar="S1,S2,...",
        help=(
            "Run --compare once per seed (comma-separated integers). "
            "Each run writes eight figures under --output-dir without overwriting prior seeds."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Global RNG seed (Python/NumPy/torch); sampling uses torch RNG after "
            "manual_seed (no generator= kwarg—unsupported on some Transformers builds)."
        ),
    )
    args = parser.parse_args()
    max_test = None if args.max_test == 0 else args.max_test
    out_dir = args.output_dir

    if args.compare or args.compare_seeds:
        if args.no_accuracy:
            print("Error: --compare requires metrics and figures; do not use --no-accuracy.")
            return
        if not args.compare and args.compare_seeds:
            print("Note: --compare-seeds implies compare mode.")
        if args.three_class or args.sample:
            print(
                "Note: --compare runs a fixed A-then-B schedule; "
                "ignoring standalone --three-class / --sample."
            )

        if args.compare_seeds:
            seed_list = [
                int(x.strip())
                for x in args.compare_seeds.split(",")
                if x.strip() != ""
            ]
            if not seed_list:
                print("Error: --compare-seeds must list at least one integer.")
                return
        else:
            seed_list = [args.seed]

        od = out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "outputs"
        )
        summary: List[Tuple[int, float | None, float | None]] = []

        for s in seed_list:
            acc_a, acc_b = run_compare_once(
                max_test=max_test,
                k_shot=args.k_shot,
                quiet=args.quiet,
                out_dir=out_dir,
                seed=s,
                temperature=args.temperature,
            )
            summary.append((s, acc_a, acc_b))
            print("\n" + "=" * 60)
            print(f"Compare finished for seed={s} (n={max_test or 'full'}).")
            print(f"  A  accuracy = {acc_a}")
            print(f"  B  accuracy = {acc_b}")
            print(f"  Figures: {od}/confusion_matrix_A_three_class_sample_seed{s}.png")
            print(f"           {od}/confusion_matrix_B_binary_greedy_seed{s}.png")
            print(f"           {od}/per_class_recall_A_three_class_sample_seed{s}.png")
            print(f"           {od}/per_class_recall_B_binary_greedy_seed{s}.png")

        if len(summary) > 1:
            a_vals = [a for _, a, _ in summary if a is not None]
            b_vals = [b for _, _, b in summary if b is not None]
            print("\n" + "=" * 60)
            print("Multi-seed summary (accuracy on SST-2 subset, same k)")
            print("=" * 60)
            print(f"{'seed':>6}  {'A':>8}  {'B':>8}")
            for s, a, b in summary:
                print(f"{s:>6}  {a if a is not None else 0.0:>8.4f}  {b if b is not None else 0.0:>8.4f}")
            if a_vals and b_vals:
                print(
                    f"  mean(A)={float(np.mean(a_vals)):.4f}  "
                    f"std(A)={float(np.std(a_vals, ddof=1)):.4f}  (sample std, n={len(a_vals)})"
                )
                print(
                    f"  mean(B)={float(np.mean(b_vals)):.4f}  "
                    f"std(B)={float(np.std(b_vals, ddof=1)):.4f}  (sample std, n={len(b_vals)})"
                )
        return

    run_experiment(
        max_test=max_test,
        k_shot=args.k_shot,
        verbose_each=not args.quiet,
        print_accuracy=not args.no_accuracy,
        three_class=args.three_class,
        do_sample=args.sample,
        temperature=args.temperature,
        output_dir=out_dir,
        figure_tag=None,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
