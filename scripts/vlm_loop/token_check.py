"""Check which tokens the VLM puts its probability on at the first answer token.

    python scripts/vlm_loop/token_check.py --share SHARE_DIR --sets SETS_CSV --set SET --questions QUESTIONS_JSON \
        --name NAME [--pyes PYES_CSV] [--first_good 10 --first_bad 10] [--towel_color "R,G,B; R,G,B"] [--top 100]
        [--device cuda:0]

The VLM check (scripts/vlm_check.py) scores a question with
    P(yes) = (P("Yes") + P("yes")) / (P("Yes") + P("yes") + P("No") + P("no")),
read at the first answer token. It reads only these four tokens. The tokenizer has more tokens for the same
words: with a leading space (" Yes", " yes", " No", " no") and in capital letters ("YES", "NO", " YES", " NO").
That is every combination of the two words, three ways to write them and with or without a leading space. This
script measures the probability of each of these twelve tokens and saves each one on its own. Every sum and
every score is computed from the saved values, so another combination can be computed later without running the
model.

It asks the questions on the videos of one set, with the same images and the same prompt as the VLM check,
and writes one row per video and question to outputs/vlm_loop/token_check/NAME.csv.

Measured columns, the probability of one token each:
    prob_Yes, prob_yes, prob_No, prob_no                          the four answer tokens
    prob_space_Yes, prob_space_yes, prob_space_No, prob_space_no  the same words with a leading space
    prob_YES, prob_NO, prob_space_YES, prob_space_NO              saved only, used in no score and no sum
    top_token, top_prob                                           the most probable token of all

Columns computed from the measured columns:
    p_yes                    (Yes + yes) / (Yes + yes + No + no), the score of the VLM check
    p_yes_without_lowercase  Yes / (Yes + No)
    p_yes_with_space         (Yes + yes + " Yes" + " yes") / (the four answer tokens + the four with a space)
    sum_answer               Yes + yes + No + no
    sum_space                " Yes" + " yes" + " No" + " no"; sum_space_yes and sum_space_no are its two parts
    sum_other                1 - sum_answer - sum_space, all other tokens (the capital-letter tokens are among them)
p_yes_saved is the value of --pyes (a pyes CSV of score.py, e.g.
scripts/vlm_loop/results/vlm_v1.0/franka_pyes_vlm_v1.0.csv); p_yes must agree with it. Without --pyes the
column is empty. The summary (min, mean, max of every token and every sum) is printed.

More files in outputs/vlm_loop/token_check/:
    NAME_top_tokens.csv  the --top most probable tokens of every answer, one row per token:
                         video, label, question, rank, token_id, token, prob
    NAME_pyes.csv, NAME_pyes_without_lowercase.csv, NAME_pyes_with_space.csv
                         the three scores in the format of score.py --pyes (one row per video: video, then
                         <question id>_p_yes for every question), to score each of them with score.py

The videos are read straight from the share folder (as run_batch.py does). With --first_good and --first_bad
only the first N good and the first M bad videos of the set are used. The frames go to a temporary folder
that is removed at the end.
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import vlm_check  # noqa: E402
from extract_mask import parse_colors  # noqa: E402
from make_set import read_sets, share_demos  # noqa: E402

ANSWER_WORDS = ("Yes", "yes", "No", "no")              # the tokens the VLM check reads
SPACE_WORDS = tuple(" " + w for w in ANSWER_WORDS)     # the same words with a leading space
EXTRA_WORDS = ("YES", "NO", " YES", " NO")             # measured and saved, used in no score and no sum
WORDS = ANSWER_WORDS + SPACE_WORDS + EXTRA_WORDS
# a computed score column and the suffix of its pyes file
SCORES = (("p_yes", "_pyes"), ("p_yes_without_lowercase", "_pyes_without_lowercase"),
          ("p_yes_with_space", "_pyes_with_space"))
OUT_DIR = REPO / "outputs" / "vlm_loop" / "token_check"


def column(word: str) -> str:
    """The column with the probability of a token: prob_Yes, prob_space_Yes, prob_YES, prob_space_YES."""
    return "prob_" + word.replace(" ", "space_")


COLUMNS = (["video", "label", "question"] + [column(w) for w in WORDS]
           + ["top_token", "top_prob", "p_yes", "p_yes_saved", "p_yes_without_lowercase", "p_yes_with_space",
              "sum_answer", "sum_space", "sum_space_yes", "sum_space_no", "sum_other"])
TOP_COLUMNS = ["video", "label", "question", "rank", "token_id", "token", "prob"]


def single_token(tokenizer, word: str) -> int:
    """The id of a word that must be one token."""
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        sys.exit(f"{word!r} is {len(ids)} tokens in this tokenizer, expected 1")
    return ids[0]


def first_token_probs(checker, images: list[Path], question: str):
    """The probability of every token at the first answer token. The input is built as in
    vlm_check.QwenChecker.p_yes."""
    from qwen_vl_utils import process_vision_info

    content = [{"type": "image", "image": p.resolve().as_uri()} for p in images]
    content.append({"type": "text", "text": f"{question} Answer Yes or No."})
    messages = [{"role": "user", "content": content}]
    text = checker.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(
        messages, image_patch_size=checker.processor.image_processor.patch_size)
    inputs = checker.processor(text=[text], images=image_inputs, videos=video_inputs,
                               return_tensors="pt").to(checker.device)
    with checker.torch.inference_mode():
        logits = checker.model(**inputs).logits[0, -1].float()
    return checker.torch.softmax(logits, -1)


def measured(probs, tokenizer, word_ids: list[int], top: int) -> tuple[dict, list[dict]]:
    """The measured columns of one answer, and its `top` most probable tokens (rank, token_id, token, prob).
    word_ids are the token ids of WORDS."""
    top_probs, top_ids = probs.topk(top)
    top_ids, top_probs = top_ids.tolist(), top_probs.tolist()
    row = dict(zip(map(column, WORDS), probs[word_ids].tolist()))
    row["top_token"], row["top_prob"] = tokenizer.decode([top_ids[0]]), top_probs[0]
    tops = [{"rank": rank, "token_id": i, "token": tokenizer.decode([i]), "prob": p}
            for rank, (i, p) in enumerate(zip(top_ids, top_probs), 1)]
    return row, tops


def computed(row: dict) -> dict:
    """The sums and scores of one answer, from its measured token probabilities."""
    yes, yes_lower, no, no_lower = (row[column(w)] for w in ANSWER_WORDS)
    space_yes = row[column(" Yes")] + row[column(" yes")]
    space_no = row[column(" No")] + row[column(" no")]
    sum_answer, sum_space = yes + yes_lower + no + no_lower, space_yes + space_no
    return {"p_yes": (yes + yes_lower) / sum_answer,
            "p_yes_without_lowercase": yes / (yes + no),
            "p_yes_with_space": (yes + yes_lower + space_yes) / (sum_answer + sum_space),
            "sum_answer": sum_answer, "sum_space": sum_space, "sum_space_yes": space_yes, "sum_space_no": space_no,
            "sum_other": 1 - sum_answer - sum_space}


def write_results(out_dir: Path, name: str, rows: list[dict], tops: list[dict]) -> Path:
    """Write NAME.csv, NAME_top_tokens.csv and one pyes file per score. Returns the path of NAME.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    for file, columns, data in ((path, COLUMNS, rows), (out_dir / f"{name}_top_tokens.csv", TOP_COLUMNS, tops)):
        with open(file, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(data)
    videos = list(dict.fromkeys(r["video"] for r in rows))          # in the order they were measured
    questions = list(dict.fromkeys(r["question"] for r in rows))
    for key, suffix in SCORES:
        value = {(r["video"], r["question"]): r[key] for r in rows}
        with open(out_dir / f"{name}{suffix}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video"] + [f"{q}_p_yes" for q in questions])
            w.writerows([v] + [value[v, q] for q in questions] for v in videos)
    return path


def counts(values) -> str:
    """How often each value occurs, most frequent first: 'No' 490, 'Yes' 10."""
    n: dict[str, int] = {}
    for v in values:
        n[v] = n.get(v, 0) + 1
    return ", ".join(f"{v!r} {k}" for v, k in sorted(n.items(), key=lambda x: -x[1]))


def print_summary(rows: list[dict], tops: list[dict], model: str) -> None:
    videos, questions = len({r["video"] for r in rows}), len({r["question"] for r in rows})
    print(f"\n{len(rows)} answers ({videos} videos x {questions} questions), model {model}")
    for word in WORDS:
        v = [r[column(word)] for r in rows]
        print(f"token {word!r:6}: min {min(v):.2e}  mean {sum(v) / len(v):.2e}  max {max(v):.2e}")
    for key, label in (("sum_answer", "four answer tokens"), ("sum_space", "four leading-space tokens"),
                       ("sum_other", "all other tokens")):
        v = [r[key] for r in rows]
        print(f"{label}: min {min(v):.6f}  mean {sum(v) / len(v):.6f}  max {max(v):.6f}")
    for key in ("p_yes_without_lowercase", "p_yes_with_space"):
        shift = [abs(r[key] - r["p_yes"]) for r in rows]
        print(f"abs({key} - p_yes): mean {sum(shift) / len(shift):.2e}  max {max(shift):.2e}")
    compared = [abs(r["p_yes"] - float(r["p_yes_saved"])) for r in rows if r["p_yes_saved"] != ""]
    if compared:
        print(f"abs(p_yes - p_yes_saved): max {max(compared):.2e} ({len(compared)} answers)")
    print("top token counts: " + counts(r["top_token"] for r in rows))
    depth, total = max(t["rank"] for t in tops), {}
    for t in tops:
        total[t["token"]] = total.get(t["token"], 0.0) + t["prob"]
    best = sorted(total.items(), key=lambda x: -x[1])[:20]
    print(f"mean probability of the 20 tokens with the most, from the {depth} saved per answer: "
          + ", ".join(f"{token!r} {s / len(rows):.2e}" for token, s in best))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", type=Path, required=True, help="the share folder with the videos (share.py)")
    p.add_argument("--sets", type=Path, required=True, help="the sets CSV (video, label, set; make_set.py)")
    p.add_argument("--set", required=True, help="the set to use, e.g. test")
    p.add_argument("--questions", type=Path, required=True, help="questions JSON")
    p.add_argument("--name", required=True, help="the output is outputs/vlm_loop/token_check/NAME.csv")
    p.add_argument("--pyes", type=Path, help="a pyes CSV (score.py) with the saved P(yes) to compare with")
    p.add_argument("--first_good", type=int, help="use only the first N good videos (with --first_bad)")
    p.add_argument("--first_bad", type=int, help="use only the first M bad videos (with --first_good)")
    p.add_argument("--towel_color", default="167,18,135")
    p.add_argument("--top", type=int, default=100, help="save this many of the most probable tokens of every answer")
    p.add_argument("--model", default=vlm_check.DEFAULT_MODEL)
    p.add_argument("--device", default="cuda:0", help="cpu or cuda:N")
    p.add_argument("--video_suffix", default="_01")
    p.add_argument("--instance_suffix", default="_instance_all")
    args = p.parse_args()
    if (args.first_good is None) != (args.first_bad is None):
        p.error("--first_good and --first_bad go together")
    if args.top < 1:
        p.error("--top must be 1 or more")

    questions = vlm_check.load_questions(args.questions)
    rows = [r for r in read_sets(args.sets) if r["set"] == args.set]
    if not rows:
        sys.exit(f"no videos of set {args.set} in {args.sets}")
    if args.first_good is not None:
        rows = ([r for r in rows if r["label"] == "good"][:args.first_good]
                + [r for r in rows if r["label"] == "bad"][:args.first_bad])
    folders = share_demos(args.share)
    missing = [r["video"] for r in rows if r["video"] not in folders]
    if missing:
        sys.exit(f"{len(missing)} videos are not in {args.share / 'videos'}: {', '.join(missing[:5])}")
    saved = {}
    if args.pyes:
        with open(args.pyes, newline="") as f:
            saved = {r["video"]: r for r in csv.DictReader(f)}
    colors = parse_colors(args.towel_color)

    checker = vlm_check.QwenChecker(args.model, args.device)
    tok = checker.processor.tokenizer
    word_ids = [single_token(tok, w) for w in WORDS]
    print(f"token ids {dict(zip(WORDS, word_ids))}", flush=True)

    out, tops = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(rows, 1):
            name = r["video"]
            video = folders[name] / f"{name}{args.video_suffix}.mp4"
            instance = folders[name] / f"{name}{args.instance_suffix}.mp4"
            images = vlm_check.question_images(video, questions, Path(tmp),
                                               instance if instance.is_file() else None, colors)
            for q in questions:
                answer = {"video": name, "label": r["label"], "question": q.id}
                row, top_rows = measured(first_token_probs(checker, images[q.id], q.text), tok, word_ids, args.top)
                row.update(computed(row))
                out.append({**answer, **row, "p_yes_saved": saved.get(name, {}).get(f"{q.id}_p_yes", "")})
                tops += [{**answer, **t} for t in top_rows]
            print(f"{i}/{len(rows)} {name}", flush=True)

    path = write_results(OUT_DIR, args.name, out, tops)
    print_summary(out, tops, args.model)
    print(path)


if __name__ == "__main__":
    main()
