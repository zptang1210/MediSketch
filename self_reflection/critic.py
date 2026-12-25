import os
import sys
from collections import Counter
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import read_image_to_openai_format, extract_json
from utils.debug_utils import dprint
from utils.retry_utils import retry
from utils.backend_factory import get_all_registered_backends
from judge.response_judge_evaluation_criteria import get_response_judge_evaluation_criteria

# define critic backends
CRITIC_BACKEND_CHOICES = [
    'gpt-5-nano', 'gpt-5-mini', 'gpt-5', 'gpt-5.1', 'gpt-5.2', 'gpt-5.4',
    'qwen3.5-9b', 'qwen3.5-27b', 'qwen3.5-9b-thinking', 'qwen3.5-27b-thinking',
    'together-kimi-k2.6',
]
DEFAULT_CRITIC_BACKEND = 'gpt-5'
assert DEFAULT_CRITIC_BACKEND in CRITIC_BACKEND_CHOICES, f"Default critic backend {DEFAULT_CRITIC_BACKEND} must be in CRITIC_BACKEND_CHOICES"
assert set(CRITIC_BACKEND_CHOICES).issubset(set(get_all_registered_backends())), "All critic backends in CRITIC_BACKEND_CHOICES must be registered in the backend factory"

def critic_results_to_score(critic_results):
    _, criteria_points = get_response_judge_evaluation_criteria()
    criterion_to_points = {criterion["bullet_point"]: criterion["points"] for criterion in criteria_points}
    total_score = sum(
        criterion_to_points.get(criterion.get("criteria"), 0)
        for criterion in critic_results["criteria_evaluation"]
        if criterion.get("judgement") == "pass"
    )
    return total_score


def _validate_critic_results(critic_results, criteria_list):
    """Validate the critic schema and its cross-field semantic consistency."""
    if not isinstance(critic_results, dict):
        raise ValueError("Critic results must be a JSON object.")

    required_fields = ["criteria_evaluation", "judgement", "suggestions"]
    for field in required_fields:
        if field not in critic_results:
            raise ValueError(f"Missing required field '{field}' in critic results.")

    evaluations = critic_results["criteria_evaluation"]
    if not isinstance(evaluations, list):
        raise ValueError("The 'criteria_evaluation' field must be a list.")
    if len(evaluations) != len(criteria_list):
        raise ValueError(
            "The 'criteria_evaluation' field must contain exactly one entry "
            f"for each of the {len(criteria_list)} expected criteria."
        )

    evaluation_names = []
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            raise ValueError("Every criteria evaluation must be a JSON object.")
        criterion = evaluation.get("criteria")
        if criterion not in criteria_list:
            raise ValueError(
                f"Criterion '{criterion}' in critic results is not in the expected criteria list."
            )
        evaluation_names.append(criterion)
        if evaluation.get("judgement") not in ["pass", "fail"]:
            raise ValueError(
                f"The 'judgement' value for criterion '{criterion}' must be either 'pass' or 'fail'."
            )
        if not isinstance(evaluation.get("explanation"), str) or not evaluation["explanation"].strip():
            raise ValueError(
                f"The 'explanation' value for criterion '{criterion}' must be a non-empty string."
            )
        if not isinstance(evaluation.get("evidence"), str) or not evaluation["evidence"].strip():
            raise ValueError(
                f"The 'evidence' value for criterion '{criterion}' must be a non-empty string."
            )

    if Counter(evaluation_names) != Counter(criteria_list):
        duplicates = sorted(name for name, count in Counter(evaluation_names).items() if count > 1)
        missing = sorted(set(criteria_list) - set(evaluation_names))
        raise ValueError(
            "The 'criteria_evaluation' field must contain every expected criterion exactly once; "
            f"duplicates={duplicates}, missing={missing}."
        )

    overall_judgement = critic_results["judgement"]
    if overall_judgement not in ["edit_response", "edit_image", "pass"]:
        raise ValueError(
            "The 'judgement' field must be one of the following values: "
            "'edit_response', 'edit_image', or 'pass'."
        )

    suggestions = critic_results["suggestions"]
    if not isinstance(suggestions, list):
        raise ValueError("The 'suggestions' field must be a list.")
    if any(not isinstance(suggestion, str) or not suggestion.strip() for suggestion in suggestions):
        raise ValueError("Every suggestion must be a non-empty string.")

    has_failed_criterion = any(
        evaluation["judgement"] == "fail" for evaluation in evaluations
    )
    if overall_judgement == "pass":
        if has_failed_criterion:
            raise ValueError(
                "Overall judgement 'pass' is inconsistent with one or more failed criteria."
            )
        if suggestions:
            raise ValueError("Overall judgement 'pass' must have an empty suggestions list.")
    else:
        if not has_failed_criterion:
            raise ValueError(
                f"Overall judgement '{overall_judgement}' requires at least one failed criterion."
            )
        if not suggestions:
            raise ValueError(
                f"Overall judgement '{overall_judgement}' requires at least one actionable suggestion."
            )

@retry()
def criticize_response(critic_backend, generated_image_path, edited_response, patient_msg, report, include_total_score=False, token_usage: dict | None = None):
    criteria, criteria_points = get_response_judge_evaluation_criteria()
    criteria_list = [criterion["bullet_point"] for criterion in criteria_points]
    system_prompt = \
    f'''
    # BACKGROUND
    A doctor is trying to respond to a patient's message expressing their concerns or questions about a medical report.
    The doctor answered the patient's message with a response that includes an illustrative image to help the patient better understand what the doctor is explaining.

    # TASK
    You are a critical judge evaluating the quality of the doctor's response that includes an illustrative image.
    Your task is two-fold:
    1) to evaluate the quality of both the generated image and the doctor's response that references the image based on a series of evaluation criteria and principles.
    2) to provide specific, actionable suggestions for improving the image and the response if they do not meet the evaluation criteria.
        - The suggestions should be detailed and programmatically actionable, which can be directly used as prompts to guide edits to the image or the response using AI.

    # INPUT
    - The patient's message expressing their concerns or questions about the medical report.
    - The doctor's response that uses the generated illustrative image to answer the patient's message.
    - The image generated to illustrate the doctor's response to the patient's message in order to help the doctor better address the patient's concerns.
    - The medical report text and any relevant images that were used as references for generating the illustrative image.
    
    # EVALUATION CRITERIA
    You will evaluate each criterion and determine if it passes or fails based on the evidence from the generated image, the doctor's response, and the medical report. The evaluation criteria are as follows:
    {criteria}

    # EVALUATION PROCESS
    You should evaluate the generated image and the doctor's response based on the above criteria in a systematic and comprehensive manner. More specifically:
    For each evaluation criterion, you should first determine whether it is violated or not. You must provide a concise explanation for your judgement and the corresponding evidence from the generated image, the doctor's response, and the medical report to support your evaluation.

    # MAKING SUGGESTIONS
    After the evaluation process, you should then provide a list of specific, actionable editing suggestions for improving the image or the response if they do not meet the evaluation criteria.
    The suggestions should be detailed and programmatically actionable, which can be directly used as prompts to guide edits to the image or the response using AI.
    Your suggestions should not violate any of the above evaluation criteria.

    More specifically:
    STEP 1: Summarize which essential principles are violated.
    STEP 2: Choose ONE overall judgement:
            - "pass": all criteria met.
            - "edit_image": image violates factual correctness, base image usage policy, or safety-first visualization sections.
            - "edit_response": image is usable/safe but response needs edits.
    STEP 3: Provide specific, programmatically actionable suggestions based on judgement:
            - If judgement="edit_response": ONLY suggest response edits; do not suggest any image changes.
            - If judgement="edit_image": ONLY suggest image edits; do not suggest any response changes.
            - If judgement="pass": do not provide any suggestions.
            REQUIREMENTS:
            1. When judgment=edit_response, DO NOT suggest any edit to the image. You should focus on providing suggestions for editing the doctor's response to make it pass all the evaluation criteria while keeping the generated image unchanged.
               When judgment=edit_image, DO NOT suggest any edit to the doctor's response. You should focus on providing a series of commands for editing the image to make it pass all the evaluation criteria. Your suggestions should be like instructions or commands that can be directly executed by an AI image editing model.
            2. The suggestions will be directly input to AI models for guiding the edits to the response and the image, so they should be detailed, definitive, and programmatically actionable.
               You should not provide general suggestions like "Make the response more relevant to the patient's message" or "Change the image to make it more accurate" or "Replace the caption with a more neutral label such as ...".
               Instead, you should provide specific instructions that can be directly used as prompts for editing, such as "Change the annotation text in the image to say 'This is the liver' instead of 'This is the kidney' to align with the medical report and the doctor’s wording" or "Edit the response to remove the incorrect statement about the diagnosis and replace it with a statement that accurately reflects what is stated in the medical report".
            3. Every suggestion you provide should not violate any of the evaluation criteria. If a suggestion violates any of the evaluation criteria, then it is not a valid suggestion and should not be included in the suggestions list.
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
            "criteria": "2",
            "judgement": "pass" or "fail",
            "explanation": "A concise explanation of the evidence and reasoning behind your judgement for this criterion.",
            "evidence": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for this criterion."
        },
        ...
        ],
        "judgement": "edit_response"/ "edit_image"/ "pass",
        "suggestions": ["The first suggestion", "The second suggestion", ...] # If the suggestion_type is "edit_response", then these suggestions should be specific, actionable instructions for editing the doctor's response. If the suggestion_type is "edit_image", then these suggestions should be specific, actionable instructions for editing the generated image.
    }
    Do not include any formatting, reasoning, or explanation outside of the specified JSON response format. The response must be a valid JSON object that can be parsed without errors.
    ''' + \
    f'''
    # VERIFICATION
    Double check the suggestions do not violate any of the evaluation criteria and the overall judgement is consistent with the criteria evaluations.
    Double check the output JSON to make sure:
    ## For the "criteria_evaluation" part of the output JSON:
    - All criteria are present as a list of dictionaries in the output JSON.
      Criteria list: {criteria_list}
    - Each criterion has a valid "judgement" value ("pass" or "fail").
    - Each criterion has a valid "explanation" value (a non-empty string that provides a concise explanation of the reasoning behind the judgement for this criterion).
    - Each criterion has a valid "evidence" value (a non-empty string that provides specific evidence from the generated image, the doctor's response, and the medical report that supports the judgement for this criterion).

    ## For the overall "judgement" field in the output JSON:
    - The "judgement" field in the output JSON must be one of the following values: "edit_response", "edit_image", or "pass".

    ## For the "suggestions" part of the output JSON:
    - The "suggestions" field is a list of strings that provide specific, actionable editing suggestions for improving the doctor's response and/or the generated image based on the evaluation of the criteria.
    - If the "judgement" field is "edit_response", then the "suggestions" field must contain specific, actionable instructions for editing the doctor's response, and should not contain any suggestions for editing the image.
    - If the "judgement" field is "edit_image", then the "suggestions" field must contain specific, actionable instructions for editing the generated image, and should not contain any suggestions for editing the doctor's response.
    - If the "judgement" field is "pass", then the "suggestions" field should be empty (i.e., an empty list) since no edits are needed or possible.
    '''

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": report})
    messages.append({"role": "user", "content": [
        {"type": "text", "text": "generated illustrative image"},
        {"type": "image_url", "image_url": {"url": read_image_to_openai_format(generated_image_path)}}
    ]})
    messages.append({"role": "user", "content": f"Patient's message: {patient_msg}\nDoctor's response: {edited_response}"})

    if critic_backend.support_structured_response():
        backend_response = critic_backend.send_request_with_response_format(
            messages, {"type": "json_object"}
        )
    else:
        backend_response = critic_backend.send_request(messages)
    parsed_response = critic_backend.parse_response(backend_response, parser_type='text_only')
    critic_results = extract_json(parsed_response)

    if token_usage is not None:
        try:
            usage = backend_response.usage
            token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage.prompt_tokens
            token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage.completion_tokens
            token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage.total_tokens
        except Exception:
            dprint("[yellow]Warning: Failed to retrieve token usage.[/yellow]")

    # Sanity and semantic consistency checks. Invalid provider responses are
    # retried by the decorator instead of being accepted as completed attempts.
    if critic_results is None:
        raise ValueError("Failed to parse critic results. The backend response may not be in the expected format or may not contain valid JSON.")
    _validate_critic_results(critic_results, criteria_list)
    if include_total_score:
        total_score = critic_results_to_score(critic_results)
        critic_results["total_score"] = total_score

    return critic_results
