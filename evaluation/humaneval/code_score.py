import os
import sys
import json
import argparse
from tqdm import tqdm

# ------------------------------
# 1. Add parent directory to path
# ------------------------------
# Assuming the structure:
# project_root/
# ├─ code_model_score/
# ├─ evaluation/
#    └─ humaneval/
#       └─ code_score.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# ------------------------------
# 2. Configure Gemini API key
# ------------------------------
import generativeai as genai
genai.configure(api_key="AIzaSyDQsbyMGRRA94VXfUL8LgFt9dHRy_xAPXQ")  # <-- replace with your real key

# ------------------------------
# 3. Import code_model_score
# ------------------------------
from code_model_score import gpt_score as gemini
from code_model_score import form_filling, answer_to_score, load_model

# ------------------------------
# 4. Import prompts
# ------------------------------
from prompts import single_step_prompt, dual_step_prompt

# ------------------------------
# 5. Other imports
# ------------------------------
import torchac


def read_data(test_cases, model, analyze_prompt, compare_prompt, temperature, file_name, overwrite):
    # Base directory: project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_dir = os.path.join(base_dir, "data", "humaneval")
    output_dir = os.path.join(base_dir, "output", "humaneval")

    language = test_cases.split("-")[0]

    # Dataset file
    dataset_path = os.path.join(data_dir, "dataset", f"{language}.json")
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    # Test cases file
    test_cases_path = os.path.join(data_dir, "test_cases", f"{test_cases}.jsonl")
    data = [json.loads(line) for line in open(test_cases_path, "r")]

    # Output file path
    test_name = test_cases.split(".")[0]
    test_output_dir = os.path.join(output_dir, test_name)
    os.makedirs(test_output_dir, exist_ok=True)
    output_path = os.path.join(test_output_dir, file_name)

    # Load or initialize output
    if os.path.exists(output_path) and not overwrite:
        with open(output_path, "r") as f:
            out = json.load(f)
    else:
        parameters = {
            "model": model,
            "compare_prompt": compare_prompt,
            "temperature": temperature,
        }
        if analyze_prompt is not None:
            parameters["analyze_prompt"] = analyze_prompt
        out = {"parameters": parameters, "data": []}

    return data, dataset, out, data_dir, output_dir


def get_pair(item, dataset, with_prefix):
    question_id = item["question_id"]
    if with_prefix:
        canonical_solution = dataset[question_id]["declaration"] + dataset[question_id]["canonical_solution"]
        program = dataset[question_id]["declaration"] + item["program"]
    else:
        canonical_solution = dataset[question_id]["canonical_solution"]
        program = item["program"] or "<empty>"
    return program, canonical_solution


def single_step_workflow(test_case, model, compare_prompt, temperature, file_name, with_prefix, return_type, overwrite):
    data, dataset, out, data_dir, output_dir = read_data(
        test_case, model, None, compare_prompt, temperature, file_name, overwrite
    )

    # Load example and nl files from absolute path
    nl_path = os.path.join(data_dir, "nl.json")
    example_path = os.path.join(data_dir, "example.json")
    with open(nl_path, "r") as f:
        nl = json.load(f)
    with open(example_path, "r") as f:
        example = json.load(f)

    start_index = 0 if overwrite else len(out["data"])

    terminators, pipeline = load_model(model)

    for item in tqdm(data[start_index:]):
        program, canonical_solution = get_pair(item, dataset, with_prefix)

        code_gpt_answer = form_filling(
            model,
            compare_prompt,
            terminators,
            pipeline,
            temperature,
            info={
                "CODE1": program,
                "CODE2": canonical_solution,
                "PROBLEM": nl[item["question_id"]],
                "EXAMPLE": example[item["question_id"]],
                "LANGUAGE": test_case.split("-")[0],
            },
        )

        code_gpt_score = answer_to_score(code_gpt_answer, return_type)

        new_result = {
            "pass": item["pass"],
            "program": program,
            "canonical_solution": canonical_solution,
            "code_gpt_score": {
                "code_gpt_score": float(code_gpt_score),
                "comparison": code_gpt_answer,
            },
            "question_id": item["question_id"],
        }
        out["data"].append(new_result)

        # Save after each step
        test_name = test_case.split(".")[0]
        test_output_dir = os.path.join(output_dir, test_name)
        os.makedirs(test_output_dir, exist_ok=True)
        with open(os.path.join(test_output_dir, file_name), "w") as f:
            json.dump(out, f, indent=4)


def dual_step_workflow(test_case, model, analyze_prompt, compare_prompt, temperature, file_name, with_prefix, return_type, overwrite):
    data, dataset, out, data_dir, output_dir = read_data(
        test_case, model, analyze_prompt, compare_prompt, temperature, file_name, overwrite
    )

    # Load nl and example files using absolute paths
    nl_path = os.path.join(data_dir, "nl.json")
    example_path = os.path.join(data_dir, "example.json")
    with open(nl_path, "r") as f:
        nl = json.load(f)
    with open(example_path, "r") as f:
        example = json.load(f)

    start_index = 0 if overwrite else len(out["data"])

    terminators, pipeline = load_model(model)

    for item in tqdm(data[start_index:]):
        program, canonical_solution = get_pair(item, dataset, with_prefix)

        nl_mistakes = form_filling(
            model,
            compare_prompt,
            terminators,
            pipeline,
            temperature,
            info={
                "CODE1": program,
                "CODE2": canonical_solution,
                "PROBLEM": nl[item["question_id"]],
                "EXAMPLE": example[item["question_id"]],
                "LANGUAGE": test_case.split("-")[0],
            },
        )

        code_gpt_answer = form_filling(
            model,
            analyze_prompt,
            terminators,
            pipeline,
            temperature,
            info={
                "MISTAKES": nl_mistakes,
                "PROBLEM": nl[item["question_id"]],
                "EXAMPLE": example[item["question_id"]],
            },
            max_tokens=10,
        )

        code_gpt_score = answer_to_score(code_gpt_answer, return_type)

        new_result = {
            "pass": item["pass"],
            "program": program,
            "canonical_solution": canonical_solution,
            "code_gpt_score": {
                "code_gpt_score": float(code_gpt_score),
                "comparison": nl_mistakes,
                "parsed_comparison": code_gpt_answer,
            },
            "question_id": item["question_id"],
        }
        out["data"].append(new_result)

        # Save after each step
        test_name = test_case.split(".")[0]
        test_output_dir = os.path.join(output_dir, test_name)
        os.makedirs(test_output_dir, exist_ok=True)
        with open(os.path.join(test_output_dir, file_name), "w") as f:
            json.dump(out, f, indent=4)


def router(test_case, model, step, temperature, with_prefix, return_type, num_samples, overwrite, analyze_prompt=None, compare_prompt=None, file_name=None):
    for index in range(num_samples):
        full_file_name = f"{file_name}-sample-{index}.json"
        print(full_file_name)
        if step == 1:
            single_step_workflow(
                test_case,
                model,
                compare_prompt,
                temperature,
                full_file_name,
                with_prefix,
                return_type,
                overwrite,
            )
        elif step == 2:
            dual_step_workflow(
                test_case,
                model,
                analyze_prompt,
                compare_prompt,
                temperature,
                full_file_name,
                with_prefix,
                return_type,
                overwrite,
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--test_case", type=str)
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--analyze_prompt", type=int, default=0)
    parser.add_argument("--compare_prompt", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--with_prefix", action="store_true")
    parser.add_argument("--return_type", type=str, default="bool")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    test_case = args.test_case
    model = args.model
    step = args.step
    analyze_prompt_index = args.analyze_prompt
    compare_prompt_index = args.compare_prompt
    temperature = args.temperature
    with_prefix = args.with_prefix
    return_type = args.return_type
    num_samples = args.num_samples
    overwrite = args.overwrite

    if step == 1:
        analyze_prompt = None
        compare_prompt = single_step_prompt[compare_prompt_index]
        file_name = f"{model}-1-{compare_prompt_index}-{temperature}" + ("-without-prefix" if not with_prefix else "")
    elif step == 2:
        analyze_prompt = dual_step_prompt["analyze_prompt"][analyze_prompt_index]
        compare_prompt = dual_step_prompt["compare_prompt"][compare_prompt_index]
        file_name = f"{model}-2-{analyze_prompt_index}-{compare_prompt_index}-{temperature}" + ("-without-prefix" if not with_prefix else "")

    router(
        test_case,
        model,
        step,
        temperature,
        with_prefix,
        return_type,
        num_samples,
        overwrite,
        analyze_prompt=analyze_prompt,
        compare_prompt=compare_prompt,
        file_name=file_name,
    )


if __name__ == "__main__":
    main()
