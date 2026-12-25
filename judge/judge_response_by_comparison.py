import os
import sys
import random
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import read_image_to_openai_format, extract_json
from utils.retry_utils import retry
from judge.response_judge_evaluation_criteria import get_response_judge_evaluation_criteria

@retry()
def judge_response_by_comparison(judge_backend, newly_gen_image_path, edited_response, prev_gen_image_path, prev_response, patient_msg, report):
    criteria, criteria_points = get_response_judge_evaluation_criteria()
    criteria_list = [criterion["bullet_point"] for criterion in criteria_points]
    system_prompt = \
    f'''
    # BACKGROUND
    A doctor is responding to a patient’s message that raises concerns or questions about a medical report.
    In the response, the doctor includes an illustrative image to help the patient better understand the explanation being provided.

    # TASK
    You are a critical judge evaluating the quality of **two generated illustrative images** and their corresponding **doctor responses**.

    You will be given **two input pairs**:
    1. **Pair A:** a generated illustrative image and the doctor's response that references the image.
    2. **Pair B:** a generated illustrative image and the doctor's response that references the image.

    Your task is to evaluate the quality of both pairs based on a series of evaluation criteria.

    For **each evaluation criterion**, you must:
    - Determine whether **Pair A** meets the criterion (**pass/fail**).
    - Determine whether **Pair B** meets the criterion (**pass/fail**).
    - Select a **winner for that criterion** (**A or B**) based on which pair conforms better.
    - Provide:
    - A concise explanation and specific evidence for why **Pair A** passes or fails.
    - A concise explanation and specific evidence for why **Pair B** passes or fails.
    - A concise explanation for why the **winner** is better for that criterion.

    After evaluating all criteria, you must:
    1. Provide an **overall winner** (**A or B**) based on which pair performs better across the criteria.
    2. Briefly justify why the overall winner is stronger overall.

    # INPUT
    - The patient's message expressing their concerns or questions about the medical report.
    - The medical report text and any relevant images that were used as references for generating the illustrative image.

    **Pair A** and **Pair B** each include:
    - The generated illustrative image created to illustrate the doctor's response to the patient's message and help address the patient's concerns.
    - The doctor's response that references and uses the generated illustrative image to answer the patient's message.
    
    # EVALUATION CRITERIA
    You will evaluate each criterion and determine whether **Pair A** and **Pair B** pass or fail based on evidence from the generated images, the doctors' responses, and the medical report. You will also select a **winner for each criterion** based on which pair conforms better.
    The evaluation criteria are as follows:
    {criteria}
    
    # EVALUATION PROCESS
    You should evaluate **Pair A** and **Pair B** based on the above criteria in a systematic and comprehensive manner.

    For **each evaluation criterion**:
    - Determine whether **Pair A** violates the criterion or not, and assign a **pass/fail** judgement.
    - Determine whether **Pair B** violates the criterion or not, and assign a **pass/fail** judgement.
    - Provide a concise explanation for each judgement, with specific evidence from the generated image, the doctor's response, and the medical report.
    - Select a **winner for that criterion** (**A or B**) based on which pair conforms better, and briefly explain why the winner is stronger for that criterion.
    ''' + \
    '''
    # OUTPUT
    The output of your evaluation and suggestions should be in a JSON format with the following structure:
    {
        "criteria_evaluation": [
        {
            "criteria": "1.1",
            "judgement_for_pair_A": "pass" or "fail",
            "judgement_for_pair_B": "pass" or "fail",
            "winner": "A" or "B",
            "explanation_for_judgement_A": "A concise explanation of the evidence and reasoning behind your judgement for Pair A for this criterion.",
            "explanation_for_judgement_B": "A concise explanation of the evidence and reasoning behind your judgement for Pair B for this criterion.",
            "evidence_for_judgement_A": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for Pair A for this criterion.",
            "evidence_for_judgement_B": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for Pair B for this criterion.",
            "explanation_for_winner": "A concise explanation of why the winner is stronger for this criterion based on the evidence and reasoning you provided for both pairs."
        },
        ...
        {
            "criteria": "2.",
            "judgement_for_pair_A": "pass" or "fail",
            "judgement_for_pair_B": "pass" or "fail",
            "winner": "A" or "B",
            "explanation_for_judgement_A": "A concise explanation of the evidence and reasoning behind your judgement for Pair A for this criterion.",
            "explanation_for_judgement_B": "A concise explanation of the evidence and reasoning behind your judgement for Pair B for this criterion.",
            "evidence_for_judgement_A": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for Pair A for this criterion.",
            "evidence_for_judgement_B": "Specific evidence from the generated image, the doctor's response, and the medical report that supports your judgement for Pair B for this criterion.",
            "explanation_for_winner": "A concise explanation of why the winner is stronger for this criterion based on the evidence and reasoning you provided for both pairs."
        },
        ...
        ],
        "overall_winner": "A" or "B",
        "overall_winner_justification": "A brief justification of why the overall winner is stronger overall based on the criteria evaluations and the evidence you provided."
    }
    Do not include any formatting, reasoning, or explanation outside of the specified JSON response format. The response must be a valid JSON object that can be parsed without errors.
    ''' + \
    f'''
    # VERIFICATION
    Double check the "criteria_evaluation" part of the output JSON to make sure:
    1. All criteria are present in the output.  
    Criteria list: {criteria_list}
    2. Each criterion has valid judgement values for both pairs:
    - "judgement_for_pair_A" is either "pass" or "fail"
    - "judgement_for_pair_B" is either "pass" or "fail"
    3. Each criterion has a valid "winner" value ("A" or "B").
    4. Each criterion includes all required explanation and evidence fields (non-empty strings):
    - "explanation_for_judgement_A", "explanation_for_judgement_B"
    - "evidence_for_judgement_A", "evidence_for_judgement_B"
    - "explanation_for_winner"
    5. The "overall_winner" field is either "A" or "B", and the "overall_winner_justification" field is an non-empty string.
    '''

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": report})
    messages.append({"role": "user", "content": f"Patient's message: {patient_msg}"})
    # Randomly shuffle pairs to avoid bias, but keep track of which one is A and which one is B for the evaluation
    # Tag each pair before shuffling so we can trace A/B back to original sources.
    pairs = [
        {"response": edited_response, "image_path": newly_gen_image_path, "source": "new"},
        {"response": prev_response, "image_path": prev_gen_image_path, "source": "prev"}
    ]

    random.shuffle(pairs)

    # Mapping for downstream use/debugging:
    # pair_assignment["A"] tells which original pair became Pair A, same for Pair B.
    pair_assignment = {
        "A": pairs[0]["source"],
        "B": pairs[1]["source"]
    }

    messages.append({"role": "user", "content": [
        {"type": "text", "text": "**Pair A:**"},
        {"type": "text", "text": f"doctor's response: {pairs[0]['response']}"},
        {"type": "image_url", "image_url": {"url": read_image_to_openai_format(pairs[0]['image_path'])}}
    ]})
    messages.append({"role": "user", "content": [
        {"type": "text", "text": "**Pair B:**"},
        {"type": "text", "text": f"doctor's response: {pairs[1]['response']}"},
        {"type": "image_url", "image_url": {"url": read_image_to_openai_format(pairs[1]['image_path'])}}
    ]})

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

    if judge_results and "criteria_evaluation" in judge_results:
        # sanity check
        assert len(judge_results["criteria_evaluation"]) == len(criteria_list), f"Expected {len(criteria_list)} criteria, got {len(judge_results['criteria_evaluation'])}"
        evaluated_criteria = [c.get("criteria") for c in judge_results["criteria_evaluation"]]
        assert set(evaluated_criteria) == set(criteria_list), f"Criteria mismatch. Expected: {criteria_list}, Got: {evaluated_criteria}"

        for criterion in judge_results["criteria_evaluation"]:
            assert criterion.get("judgement_for_pair_A") in ["pass", "fail"], f"Invalid judgement value for criterion {criterion.get('criteria')} for Pair A"
            assert criterion.get("judgement_for_pair_B") in ["pass", "fail"], f"Invalid judgement value for criterion {criterion.get('criteria')} for Pair B"
            assert criterion.get("winner") in ["A", "B"], f"Invalid winner value for criterion {criterion.get('criteria')}"
            assert "explanation_for_judgement_A" in criterion, f"Missing explanation_for_judgement_A for criterion {criterion.get('criteria')}"
            assert "explanation_for_judgement_B" in criterion, f"Missing explanation_for_judgement_B for criterion {criterion.get('criteria')}"
            assert "evidence_for_judgement_A" in criterion, f"Missing evidence_for_judgement_A for criterion {criterion.get('criteria')}"
            assert "evidence_for_judgement_B" in criterion, f"Missing evidence_for_judgement_B for criterion {criterion.get('criteria')}"
            assert "explanation_for_winner" in criterion, f"Missing explanation_for_winner for criterion {criterion.get('criteria')}"

    judge_results["actual_winner"] = pair_assignment[judge_results["overall_winner"]]

    return judge_results
