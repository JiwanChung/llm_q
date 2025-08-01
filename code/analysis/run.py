from dataclasses import dataclass
import json
import pickle
from pathlib import Path
from typing import Literal

import tyro
from datasets import load_dataset
import torch

from pipe.generate import generate_reasonings
from pipe.verify import check_correctness
from pipe.score import get_scores


@dataclass
class Config:
    data: Literal["aime24", "aime25"] = "aime24"
    num_samples: int = 8
    max_tokens: int = 24000
    gen_model: str = "Qwen/Qwen3-8b"
    score_model: str = "Qwen/Qwen3-8b"
    batch_size: int = 2

    debug: bool = False


def load_data(name: str, debug: bool = False):
    ids, questions, answers = [], [], []
    if name in ["aime24", "aime25"]:
        dataset = load_dataset(f"math-ai/{name}")
        for i, row in enumerate(dataset["test"]):
            ids.append(str(i + 1))
            questions.append(row["problem"])

            if name == "aime24":
                answers.append(row["solution"])
            else:
                answer = row["answer"]
                answers.append(f"\boxed{{{answer}}}")
            if debug:
                break
    else:
        raise NotImplementedError(f"Invalid data name: {name}")
    return ids, questions, answers


def get_exp_id(args):
    gen_model = args.gen_model.split("/")[1].replace(".", "-")
    score_model = args.score_model.split("/")[1].replace(".", "-")
    name = f"data_{args.data}_gen_{gen_model}_n_{args.num_samples}_len_{args.max_tokens}_score_{score_model}"
    if args.debug:
        name = "debug_" + name
    return name


def get_gen_id(args):
    gen_model = args.gen_model.split("/")[1].replace(".", "-")
    name = f"{args.data}_gen_{gen_model}_n_{args.num_samples}_len_{args.max_tokens}"
    if args.debug:
        name = "debug_" + name
    return name


def wrap_cache(args, fn, **kwargs):
    exp_id: str = get_gen_id(args)
    root = Path("./outputs/cache")
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"{exp_id}.json"

    if not path.is_file():
        outputs = fn(**kwargs)

        with open(path, "w") as f:
            json.dump(outputs, f, indent=4)

    with open(path) as f:
        outputs = json.load(f)
    return outputs


def save(args, outputs, questions, answers, labels, scores):
    exp_id: str = get_exp_id(args)
    root = Path("./outputs/final")
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"{exp_id}.pkl"

    dump = {}
    for i, output in enumerate(outputs):
        dump[i] = {
            "question": questions[i],
            "answer": answers[i],
        }
        per_sample = []
        for j, o in enumerate(output):
            per_sample.append(
                {
                    "hypo": labels[i][j][1],
                    "gt": labels[i][j][2],
                    "correct": labels[i][j][0],
                    **scores[i][j],
                }
            )
        dump[i]["samples"] = per_sample

    with open(path, "wb") as f:
        pickle.dump(dump, f)


def main():
    args = tyro.cli(Config)

    exp_id: str = get_exp_id(args)
    root = Path("./outputs/final")
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"{exp_id}.pkl"
    if path.is_file():
        exit()

    ids, questions, answers = load_data(args.data, args.debug)
    # get n reasoning paths per que
    print("generating hypos")
    outputs = wrap_cache(
        args,
        generate_reasonings,
        questions=questions,
        n=args.num_samples,
        max_tokens=args.max_tokens,
        model=args.gen_model,
    )
    # annotate true/false
    print("checking correctness")
    labels = check_correctness(outputs, answers)

    torch.cuda.empty_cache()
    print("getting scores")
    scores = get_scores(outputs, model=args.score_model, batch_size=args.batch_size)

    save(args, outputs, questions, answers, labels, scores)


if __name__ == "__main__":
    main()
    print("done")
