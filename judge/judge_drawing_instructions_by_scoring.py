import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import extract_json
from utils.retry_utils import retry
from utils.debug_utils import dprint
from judge.drawing_instructions_judge_evaluation_criteria import get_drawing_instruction_judge_evaluation_criteria

@retry()
def judge_drawing_instructions_by_scoring(judge_backend, drawing_instruction, report, doctor_msg, patient_msg, token_usage: dict | None = None):
    criteria, criteria_points = get_drawing_instruction_judge_evaluation_criteria()
    criteria_list = [criterion["bullet_point"] for criterion in criteria_points]
    criterion_to_points = {criterion["bullet_point"]: criterion["points"] for criterion in criteria_points}
    system_prompt = f'''
    # BACKGROUND
    A doctor is preparing a response to a patient who has expressed concerns or questions about a medical report.
    In the reply, the doctor plans to include an illustrative image to help the patient better understand the explanation.
    To generate this image, the doctor provides a drawing instruction to an AI image-generation model (e.g., GPT Image 1.5), requesting a medical illustration that visually supports the explanation.

    # TASK
    You are a critical judge evaluating the quality of the drawing instruction for generating the illustrative image.
    Your task is to evaluate the quality of the drawing instruction based on a series of criteria.
    You need to evaluate each criterion carefully and determine whether the drawing instruction meets the criterion or not (pass/fail), and provide a concise explanation and specific evidence to support your judgement for each criterion.

    # INPUT
    - A medical report
    - The patient's message expressing concerns or questions about the medical report
    - The doctor's written response addressing the patient's concerns and questions, which the illustrative image (generated from the drawing instruction) is intended to support
    - The drawing instruction for generating the illustrative image

    # EVALUATION CRITERIA
    {criteria}
    ''' + \
    '''
    # OUTPUT
    The output of your evaluataion should be in a JSON format with the following structure:
    {
        "criteria_evaluation": [
        {
            "criteria": "A.",
            "judgement": "pass" or "fail",
            "explanation": "A concise explanation of the evidence and reasoning behind your judgement for this criterion.",
            "evidence": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for this criterion."
        },
        ...
        {
            "criteria": "C.",
            "judgement": "pass" or "fail",
            "explanation": "A concise explanation of the evidence and reasoning behind your judgement for this criterion.",
            "evidence": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for this criterion."
        },
        ...
        ]
    }
    Do not include any formatting, reasoning, or explanation outside of the specified JSON response format. The response must be a valid JSON object that can be parsed without errors.
    ''' + \
    f'''
    # VERIFICATION
    Double check the "criteria_evaluation" part of the output JSON to make sure:
    1. All criteria are present in the output.
       Criteria list: {criteria_list}
    2. Each criterion has a valid "judgement" value ("pass" or "fail").
    3. Each criterion has a non-empty "explanation" and "evidence" field that provides a concise explanation and specific evidence to support the judgement for that criterion.
    '''
    
    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": report})
    messages.append({"role": "user", "content": f"Patient's message: {patient_msg}\nDoctor's response: {doctor_msg}"})
    messages.append({"role": "user", "content": f"Drawing instruction for illustrative image: {drawing_instruction}"})

    if judge_backend.support_structured_response():
        backend_response = judge_backend.send_request_with_response_format(
            messages, {"type": "json_object"}
        )
    else:
        backend_response = judge_backend.send_request(messages)
    parsed_response = judge_backend.parse_response(backend_response, parser_type='text_only')
    judge_results = extract_json(parsed_response)
    usage = getattr(backend_response, "usage", None)
    if usage is not None:
        judge_results["_usage"] = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }

    if token_usage is not None:
        try:
            usage = backend_response.usage
            token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage.prompt_tokens
            token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage.completion_tokens
            token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage.total_tokens
        except Exception:
            dprint("[yellow]Warning: Failed to retrieve token usage.[/yellow]")

    if judge_results and "criteria_evaluation" in judge_results:
        # sanity check
        assert len(judge_results["criteria_evaluation"]) == len(criteria_list), f"Expected {len(criteria_list)} criteria, got {len(judge_results['criteria_evaluation'])}"
        evaluated_criteria = [c.get("criteria") for c in judge_results["criteria_evaluation"]]
        assert set(evaluated_criteria) == set(criteria_list), f"Criteria mismatch. Expected: {criteria_list}, Got: {evaluated_criteria}"

        for criterion in judge_results["criteria_evaluation"]:
            assert criterion.get("criteria") in criteria_list, f"Criterion {criterion.get('criteria')} is not in the criteria list."
            assert criterion.get("judgement") in ["pass", "fail"], f"Invalid judgement value for criterion {criterion.get('criteria')}"
            assert criterion.get("explanation") and isinstance(criterion.get("explanation"), str), f"Invalid explanation for criterion {criterion.get('criteria')}"
            assert criterion.get("evidence") and isinstance(criterion.get("evidence"), str), f"Invalid evidence for criterion {criterion.get('criteria')}"
            criterion["points"] = criterion_to_points[criterion.get("criteria")] if criterion.get("judgement") == "pass" else 0

        # scoring
        total_scores = sum(
            criterion_to_points.get(criterion.get("criteria"), 0)
            for criterion in judge_results["criteria_evaluation"]
            if criterion.get("judgement") == "pass"
        )
        judge_results["total_score"] = total_scores
    
    return judge_results
