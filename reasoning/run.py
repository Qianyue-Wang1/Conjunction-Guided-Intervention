import argparse
import json
import time
from pathlib import Path
from configs.settings import FEEDBACK
from . import client, llm_as_a_judge


def feed_back_transformation(llm_eval, feedback_message):
    feedback_type = llm_eval.lower().replace("imcomplete", "incomplete")  # Contains feedback type and feedback information
    mind_content = ""
    with open(FEEDBACK, 'r', encoding='utf-8') as f:
        FEEDBACK_MIND_CONTENT = json.load(f)
    if "correct and complete" in feedback_type:
        mind_content = FEEDBACK_MIND_CONTENT["yes,correct and complete"]
        mind_content = mind_content + "</reasoning_feedback>\nThe Final answer to the question is:"

    elif "correct but incomplete" in feedback_type:
        mind_content = FEEDBACK_MIND_CONTENT["yes,correct but imcomplete"]
        mind_content = mind_content + "</reasoning_feedback>\n The continue further reasoning to the question is:"

    elif "right track" in feedback_type or "little error" in feedback_type:
        mind_content = FEEDBACK_MIND_CONTENT["yes,correct with little error"]
        suggestion = feedback_message
        mind_content = mind_content + suggestion + "</reasoning_feedback>\n The continue reasoning to the question is:"

    elif "incorrect reasoning" in feedback_type:
        mind_content = FEEDBACK_MIND_CONTENT["no,incorrect reasoning"]
        suggestion = feedback_message
        mind_content = mind_content + suggestion + "</reasoning_feedback>\n The new reasoning to the question is:"
    else:
        mind_content = "\n<reasoning_feedback>\n" + "further along your current reasoning without exploration of new reasoning." + "</reasoning_feedback>\n The continue further reasoning to the question is:"

    return mind_content

def chat_history_construct(question):
    chat_history = []
    chat_history.append({"role": "user", "content": question + "\n Please reason step by step and place the final answer in \\boxed{}"})

    return chat_history

def get_eval_llm(question, reasoning):
    # Fill question and reasoning into the corresponding positions of evaluate to construct prompt. Use langchain
    eval_result = llm_as_a_judge.llm_eval(question=question, reasoning=reasoning)
    message = ''
    if "Suggestions" in eval_result:
        try:
            message = eval_result.split(":")[-1]
        except:
            message = ''

    return eval_result, message

def get_eval_human(question, reasoning):
    print("Please evaluate the following reasoning:")
    print("Given question:")
    print(question)
    print("="*50)
    print("Reasoning process:")
    print(reasoning)
    print("="*50)
    print("Please evaluate the effectiveness of the reasoning for the question and select one of the following four options as your evaluation result:")
    print("For the given question, the reasoning is:")
    print("1. yes,correct and complete. The reasoning has contained the final answer to the question.")
    print("2. yes,correct but incomplete. The reasoning is correct but does not contain the final answer to the question.")
    print("3. yes,correct with little error. The reasoning is correct but contains some minor errors.")
    print("4. no,incorrect reasoning. The reasoning is incorrect and cannot lead to the correct answer.")
    print("Enter a number (1-4) as your evaluation result:")
    eval_res = int(input("Please enter the evaluation result: "))
    if eval_res == 1:
        return "yes,correct and complete", ''
    elif eval_res == 2:
        return "yes,correct but incomplete", ''
    elif eval_res == 3:
        message = input("Please enter your reasoning guidance: ")
        return "yes,correct with little error", message
    elif eval_res == 4:
        message = input("Please enter your reasoning guidance: ")
        return "no,incorrect reasoning", message


STOPS = ["\n\nWait", "Wait", "wait", "But wait", "alternative", "Alternative"]


def think_with_me(question, model="llm", stop_tokens=STOPS):
    history = chat_history_construct(question)
    trace = [{"role": "user", "content": question}]
    reasons, generation_times, feedback_times = [], [], []
    reasoning = ""
    final = False
    evaluate = get_eval_llm if model == "llm" else get_eval_human
    while True:
        start = time.monotonic()
        for _ in range(9 if reasons else 1):
            text, paused, reason = client.generate(history, stop_tokens)
            if len(text) >= 5 or not paused:
                break
        generation_times.append(time.monotonic() - start)
        reasoning += text
        trace.append({"role": "assistant", "content": text})
        reasons.append(reason)
        if final or not paused:
            break
        if history[-1]["role"] == "user":
            history.append({"role": "assistant", "content": "", "partial": True})
        history[-1]["content"] += text
        start = time.monotonic()
        if len(feedback_times) >= 10:
            verdict, message = "yes, correct and complete", ""
        else:
            verdict, message = evaluate(question, reasoning)
        if not verdict:
            break
        feedback_times.append(time.monotonic() - start)
        trace.append({"role": "evaluator", "content": verdict})
        history[-1]["content"] += feed_back_transformation(verdict, message)
        final = "correct and complete" in verdict.lower()
    return reasoning, trace, len(feedback_times), reasons, generation_times, feedback_times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/results.jsonl"))
    parser.add_argument("--model", choices=["llm", "human"], default="llm")
    args = parser.parse_args()
    if args.dataset.resolve() == args.output.resolve():
        parser.error("Output must differ from dataset")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("pre_reasoning", "total_interaction", "inter_count", "stop_reason",
              "times_model", "times_inter")
    with args.dataset.open(encoding="utf8") as source, args.output.open("a", encoding="utf8") as dest:
        for line in source:
            if line.strip():
                row = json.loads(line)
                row.update(zip(fields, think_with_me(row["question"], args.model)))
                print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)


if __name__ == "__main__":
    main()
