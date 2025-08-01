from collections import defaultdict
from dataclasses import dataclass
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
import io
import gradio as gr
import tyro
import numpy as np


@dataclass
class Config:
    port: int = 8901

    debug: bool = False


args = tyro.cli(Config)


cols_ord = ["data", "gen", "problem", "response", "score"]
storage = {
    "data": None,
    "gen": None,
    "problem": None,
    "response": None,
    "score_type": "p",
    "score": None,
}
opts = {
    "data": [],
    "gen": [],
    "problem": [],
    "response": [],
    "score_type": ["q", "v", "lp", "p"],
    "score": [],
}


def infinite_defaultdict():
    return defaultdict(infinite_defaultdict)


def format_data(d):
    return d


print("loading data")
# load data
data = {}
cols = infinite_defaultdict()
for path in Path("./outputs/final").glob("*.pkl"):
    key = path.stem

    if args.debug:
        key = key.removeprefix("debug_")
    else:
        if key.startswith("debug_"):
            continue

    key_data, key_rest = key.split("_gen_")
    key_gen, key_score = key_rest.split("_score_")
    key_data = key_data.removeprefix("data_")
    key = (key_data, key_gen, key_score)
    if key_data not in opts["data"]:
        opts["data"].append(key_data)

    with open(path, "rb") as f:
        dump = [format_data(row) for row in pickle.load(f).values()]
    for i, problem in enumerate(dump):
        for j, response in enumerate(problem["samples"]):
            response_key = f"{j}: {response['correct']}"
            cols[key_data][key_gen][i][response_key][key_score] = True
    data[key] = dump

assert data
# select data -> gen_model -> problem -> response -> score_type -> score_model


def retrieve_data():
    key = (storage["data"], storage["gen"], storage["score"])
    curr_data = data[key]
    problem = curr_data[storage["problem"]]

    response_idx = int(storage["response"].split(":")[0])
    response = problem["samples"][response_idx]
    score = response[storage["score_type"]]
    tokens = response["tokens"]

    return (
        problem["question"],
        response["hypo"],
        response["gt"],
        response["correct"],
        score,
        tokens,
    )


def color_for_v(v, min_lp=-10, max_lp=0):
    r = int(255 * (1 - v))
    g = int(255 * v)
    return f"rgb({r},{g},0)"


def _show_data(score: np.array, tokens: list[str], normalize: bool = True):
    # cut turn end
    score = score[:-3]
    tokens = tokens[:-3]
    strength = score.copy()
    if normalize:
        strength = (strength - strength.min()) / (strength.max() - strength.min())

    # Create colored HTML
    html = ""
    for token, v, colorv in zip(tokens, score, strength):
        # token_text = tokenizer.convert_tokens_to_string([token])
        color = color_for_v(colorv)
        #     html += f"""
        # <span
        #     style="background-color:{color}; padding:1px; margin:1px; border-radius:3px;"
        #     title="{v:.6f}">
        #     {token}
        # </span>"""
        html += f"""
    <span style="background-color:{color}; padding:2px 4px; margin:1px; border-radius:3px; display:inline-block; text-align:center;">
        <span style="font-size: 14px;">{token}</span><br>
        <span style="font-size: 10px; color: black;">{colorv:.4f}</span><br>
        <span style="font-size: 10px; color: black;">{v:.4f}</span>
    </span>
    """

    return html


def normalize(arr):
    return (arr - arr.min()) / (arr.max() - arr.min())


def _get_chart(width=1920, height=480, dpi=100):
    key = (storage["data"], storage["gen"], storage["score"])
    curr_data = data[key]
    problem = curr_data[storage["problem"]]

    response_idx = int(storage["response"].split(":")[0])
    response = problem["samples"][response_idx]
    scores = {k: response[k][1:-3] for k in opts["score_type"] if k in ["q", "v"]}

    # Create figure
    figsize = (width / dpi, height / dpi)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    for score_type, values in scores.items():
        ax.plot(values, label=score_type)

    ax.set_title("Score Plot")
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 8192)

    # Save to buffer
    buf = io.BytesIO()
    fig.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    # Convert to PIL image
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    image = Image.fromarray(np.asarray(image))
    return image


def show_data():
    que, hypo, gt, label, score, tokens = retrieve_data()
    html = _show_data(score, tokens)
    chart = _get_chart()
    return que, hypo, gt, str(label), chart, html


def update_keys(val, depth: int):
    recur = cols
    for i in range(len(cols_ord)):
        name = cols_ord[i]
        if i < depth:
            selected = storage[name]
        elif i == depth:
            storage[name] = val
            selected = val
        else:
            # set opts
            if name == "problem":
                _opts = (0, max(list(recur.keys())) + 1)
                if _opts[1] - _opts[0] < 1:
                    raise ValueError(_opts, list(recur.keys()))
            else:
                _opts = list(sorted(list(recur.keys())))
                # select first
                if len(_opts) == 0:
                    return
            opts[name] = _opts
            selected = _opts[0]
            storage[name] = selected
        recur = recur[selected]


def show_selectables():
    return (
        gr.update(value=storage["data"], choices=opts["data"]),
        gr.update(value=storage["gen"], choices=opts["gen"]),
        gr.update(
            value=storage["problem"],
            minimum=opts["problem"][0],
            maximum=opts["problem"][1],
        ),
        gr.update(value=storage["response"], choices=opts["response"]),
        gr.update(value=storage["score_type"], choices=opts["score_type"]),
        gr.update(value=storage["score"], choices=opts["score"]),
    )


def select_data(data_type: str):
    update_keys(data_type, depth=0)
    storage["score"] = opts["score"][0]
    return *show_selectables(), *show_data()


def select_gen(gen_type: str):
    update_keys(gen_type, depth=1)
    return *show_selectables(), *show_data()


def select_problem(problem_idx: int):
    update_keys(problem_idx, depth=2)
    return *show_selectables(), *show_data()


def select_response(response_key: str):
    update_keys(response_key, depth=3)
    return *show_selectables(), *show_data()


def select_score_type(score_type: str):
    storage["score_type"] = score_type
    return *show_selectables(), *show_data()


def select_score(score_v: str):
    storage["score"] = score_v
    return *show_selectables(), *show_data()


opts["data"] = list(sorted(list(opts["data"])))


with gr.Blocks() as demo:
    gr.Markdown("# 🎯 Token Likelihood Viewer")

    with gr.Row():
        data_dd = gr.Dropdown(choices=opts["data"], label="Data", interactive=True)
        gen_dd = gr.Dropdown(choices=opts["gen"], label="Gen Model", interactive=True)
        problem_slider = gr.Slider(
            minimum=0, maximum=1, step=1, label="Problem index", interactive=True
        )
        response_dd = gr.Dropdown(
            choices=opts["response"], label="Response", interactive=True
        )
        score_type_dd = gr.Dropdown(
            choices=opts["score_type"], label="Score type", interactive=True
        )

        score_dd = gr.Dropdown(
            choices=opts["score"], label="Score Model", interactive=True
        )

    with gr.Row():
        question = gr.Textbox(label="Question", lines=2)
        hypo = gr.Textbox(label="Hypothesis")
        gt = gr.Textbox(label="Ground Truth")
        label = gr.Textbox(label="Correctness")
    with gr.Row():
        chart_out = gr.Image(label="chart")
    with gr.Row():
        html_out = gr.HTML(label="Token-wise Scores")

    outputs = [
        data_dd,
        gen_dd,
        problem_slider,
        response_dd,
        score_type_dd,
        score_dd,
        question,
        hypo,
        gt,
        label,
        chart_out,
        html_out,
    ]

    # Selectors trigger updates
    data_dd.change(
        select_data,
        inputs=data_dd,
        outputs=outputs,
    )
    gen_dd.change(
        select_gen,
        inputs=gen_dd,
        outputs=outputs,
    )
    problem_slider.change(
        select_problem,
        inputs=problem_slider,
        outputs=outputs,
    )
    response_dd.change(
        select_response,
        inputs=response_dd,
        outputs=outputs,
    )
    score_type_dd.change(
        select_score_type,
        inputs=score_type_dd,
        outputs=outputs,
    )
    score_dd.change(
        select_score,
        inputs=score_dd,
        outputs=outputs,
    )

    # Initial load
    demo.load(
        fn=select_data,
        inputs=data_dd,
        outputs=outputs,
    )


demo.launch(server_port=args.port, share=True)
