from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn.functional as F
import re

# --- 1. Generate multiple outputs with vLLM ---
llm = LLM(model="qwen-7b-v1")


def generate_reasonings(question, n=3):
    prompt = f"Math problem: {question}\nLet's think step-by-step."
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        max_tokens=128,
        num_return_sequences=n,
        return_logits=True,  # logits only for last token
    )
    outputs = llm.generate(prompt, sampling_params)
    return outputs


# --- 2. Extract answer from output text ---
def extract_answer(text):
    m = re.search(r"Answer:\s*([-\d\.]+)", text)
    if m:
        return float(m.group(1))
    return None


def check_correctness(pred, true, tol=1e-3):
    if pred is None:
        return False
    return abs(pred - true) < tol


# --- 3. Get token-level logits and logprobs from Huggingface model ---
tokenizer = AutoTokenizer.from_pretrained("qwen-7b-v1")
hf_model = AutoModelForCausalLM.from_pretrained("qwen-7b-v1")
hf_model.eval()


def get_token_logits_and_logprobs(text):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = hf_model(**inputs)
    logits = outputs.logits[0]  # [seq_len, vocab_size]
    log_probs = torch.log_softmax(logits, dim=-1)  # per-token log probs
    tokens = inputs.input_ids[0]
    token_logprobs = log_probs[range(len(tokens)), tokens]
    return tokens, logits, token_logprobs


# --- 4. Visualize (basic text + matplotlib example) ---
import matplotlib.pyplot as plt


def visualize(text, tokens, logits, token_logprobs, pred_answer, correct):
    print("Generated text:")
    print(text)
    print(f"Predicted answer: {pred_answer} (Correct: {correct})")
    print("Per-token log probabilities:")
    print(token_logprobs.tolist())

    # Plot log probabilities
    plt.plot(token_logprobs.cpu().numpy(), label="Token log probability")
    plt.xlabel("Token position")
    plt.ylabel("Log probability")
    plt.title("Token-wise log probabilities")
    plt.legend()
    plt.show()


# --- Main flow example ---
question = "If a train travels 60 miles in 1.5 hours, what is its speed?"
true_answer = 40.0

outputs = generate_reasonings(question, n=3)

for i, out in enumerate(outputs):
    text = out.text
    pred_answer = extract_answer(text)
    correct = check_correctness(pred_answer, true_answer)

    # Get full token logits & logprobs from HF model
    tokens, logits, token_logprobs = get_token_logits_and_logprobs(text)

    print(f"\n--- Output {i+1} ---")
    visualize(text, tokens, logits, token_logprobs, pred_answer, correct)
