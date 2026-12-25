import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import read_image_to_openai_format, extract_json
from utils.debug_utils import dprint
from utils.retry_utils import retry
from judge.response_judge_evaluation_criteria import get_response_judge_evaluation_criteria

@retry()
def judge_response_by_scoring(judge_backend, generated_image_path, edited_response, patient_msg, report, token_usage: dict | None = None):
    criteria, criteria_points = get_response_judge_evaluation_criteria()
    criteria_list = [criterion["bullet_point"] for criterion in criteria_points]
    criterion_to_points = {criterion["bullet_point"]: criterion["points"] for criterion in criteria_points}
    system_prompt = \
    f'''
    # BACKGROUND
    A doctor is responding to a patient’s message that raises concerns or questions about a medical report.
    In the response, the doctor includes an illustrative image to help the patient better understand the explanation being provided.

    # TASK
    You are a critical judge evaluating the quality of the doctor's response that includes an illustrative image.
    Your task is to evaluate the quality of both the generated image and the doctor's response that references the image based on a series of evaluation criteria.
    You need to evaluate each criterion carefully and determine whether the generated image and the doctor's response meet the criterion or not (pass/fail), and provide a concise explanation and specific evidence to support your judgement for each criterion.

    # INPUT
    - The image generated to illustrate the doctor's response to the patient's message in order to help the doctor better address the patient's concerns.
    - The patient's message expressing their concerns or questions about the medical report.
    - The doctor's response that uses the generated illustrative image to answer the patient's message.
    - The medical report text and any relevant images that were used as references for generating the illustrative image.
    
    # EVALUATION CRITERIA
    You will evaluate each criterion and determine if it passes or fails based on the evidence from the generated image, the doctor's response, and the medical report. The evaluation criteria are as follows:
    {criteria}

    # EVALUATION PROCESS
    You should evaluate the generated image and the doctor's response based on the above criteria in a systematic and comprehensive manner. More specifically:
    For each evaluation criterion, you should first determine whether it is violated or not. You must provide a concise explanation for your judgement and the corresponding evidence from the generated image, the doctor's response, and the medical report to support your evaluation.
    If the criterion is met, then you should give a "pass" judgement. If the criterion is violated, then you should give a "fail" judgement.
    ''' + \
    '''
    # OUTPUT
    The output of your evaluation and suggestions should be in a JSON format with the following structure:
    {
        "criteria_evaluation": [
        {
            "criteria": "1.1",
            "judgement": "pass" or "fail",
            "explanation": "A concise explanation of the evidence and reasoning behind your judgement for this criterion.",
            "evidence": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for this criterion."
        },
        ...
        {
            "criteria": "2.",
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
    messages.append({"role": "user", "content": [
        {"type": "text", "text": "generated illustrative image"},
        {"type": "image_url", "image_url": {"url": read_image_to_openai_format(generated_image_path)}}
    ]})
    messages.append({"role": "user", "content": f"Patient's message: {patient_msg}\nDoctor's response: {edited_response}"})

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
