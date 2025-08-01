from math_verify import parse, verify


def do_verify(hypo: str, gt: str) -> tuple[bool, str, str]:
    x = parse(hypo)
    y = parse(gt)
    return verify(x, y), x, y


def check_correctness(outputs, answers):
    # use math-verify
    return [
        [do_verify(hypo, a) for prompt, hypo in o] for o, a in zip(outputs, answers)
    ]
