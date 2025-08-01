import math
from itertools import islice, chain
from typing import Optional

from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def split_batch(tensor, mask, lens, dtype=float):
    outs = []
    for v, m, le in zip(tensor, mask, lens):
        v_ = v[le - 1 :]
        m_ = m[le - 1 :]
        outs.append(v_[m_].to(dtype).cpu().numpy())
    return outs


def batchify(data, batch_size):
    it = iter(data)
    while True:
        chunk = list(islice(it, batch_size))
        if not chunk:
            break
        yield chunk


def build_conv(prompt, response: Optional[str] = None):
    conv = [
        {"role": "user", "content": prompt},
    ]
    if response is not None:
        conv.append({"role": "assistant", "content": response})
    return conv


def get_scores(outputs: list[list[tuple[str, str]]], model: str, batch_size: int = 1):
    tokenizer = AutoTokenizer.from_pretrained(model)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.float16, device_map="auto"
    )
    hf_model.eval()

    def get_score_batch(batch: list[tuple[str, str]]):
        # Convert to HF-style chat format
        dialogs = []
        prompt_lens = []
        tokenizer.padding_side = "right"
        for sample in batch:
            dialogs.append(
                tokenizer.apply_chat_template(
                    build_conv(*sample), tokenize=False, add_generation_prompt=False
                )
            )
            prompt_lens.append(
                len(
                    tokenizer.apply_chat_template(
                        build_conv(sample[0]),
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
            )

        # Tokenize the entire batch
        inputs = tokenizer(
            dialogs, return_tensors="pt", padding=True, truncation=True
        ).to(hf_model.device)

        with torch.no_grad():
            outputs = hf_model(**inputs)
            logits = outputs.logits[:, :-1]  # BLV
            zs = torch.logsumexp(logits, dim=-1, keepdims=True)
            lps = logits - zs
        tgts = inputs.input_ids[:, 1:]

        q = logits.gather(-1, tgts[..., None]).squeeze(-1)
        v = zs.squeeze(-1)
        lp = lps.gather(-1, tgts[..., None]).squeeze(-1)
        p = lp.exp()

        att_mask = tgts != tokenizer.pad_token_id
        q = split_batch(q, att_mask, prompt_lens)
        v = split_batch(v, att_mask, prompt_lens)
        lp = split_batch(lp, att_mask, prompt_lens)
        p = split_batch(p, att_mask, prompt_lens)
        tokens = split_batch(tgts, att_mask, prompt_lens, dtype=int)

        tokens_txt = [tokenizer.convert_ids_to_tokens(sample) for sample in tokens]
        responses = [tokenizer.decode(sample) for sample in tokens]

        return [
            dict(zip(["q", "v", "lp", "p", "ids", "tokens", "response"], row))
            for row in zip(q, v, lp, p, tokens, tokens_txt, responses)
        ]

    # 3. Run in batches
    flat_outputs = list(chain(*outputs))
    flat_results = []
    for batch in tqdm(
        batchify(flat_outputs, batch_size),
        total=math.ceil(len(flat_outputs) / batch_size),
        desc="getting scores",
    ):
        batch_result = get_score_batch(batch)
        flat_results.extend(batch_result)

    # 4. Restructure to match original nested output
    idx = 0
    final_results = []
    for samples in outputs:
        n_samples = len(samples)
        final_results.append(flat_results[idx : idx + n_samples])
        idx += n_samples

    del hf_model
    return final_results
