import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import read_image_to_openai_format
from utils.debug_utils import dprint
from utils.retry_utils import retry
from self_reflection.self_reflection_utils import save_image
from experiments.generate_image_illustration_and_response import edit_response_to_include_image_reference as _edit_response_to_include_image_reference

edit_response_to_include_image_reference = retry()(_edit_response_to_include_image_reference)

@retry()
def edit_image_with_suggestions(gpt_image_backend, generated_image_path, suggestions, report_text, base_images, doctor_text_response, image_save_dir, image_name=None, token_usage: dict | None = None):
    system_prompt = f'''
    # TASK
    You will be given an illustrative image that has been generated to support a doctor's explanation to a patient's message.
    Your task is to edit the image based on the specific actionable suggestions for improving the image. Each suggestion is directly tied to a specific violation of the evaluation criteria for the generated image.
    You must follow the suggestions exactly as provided to edit the image. The suggestions may include specific instructions on how to modify the visual elements of the image, such as adding, removing, or altering markers, colors, text, or layout.
    Do not make any additional changes to the image that are not explicitly stated in the suggestions.

    # INPUT
    - A set of images. The first image is the generated illustrative image that needs to be edited based on the provided suggestions. The subsequent images are the original medical images from the report that can be used as references for editing the illustrative image.
    - A list of specific actionable suggestions for improving the image.
    - The original doctor's explanation that the image is intended to illustrate for the patient's better understanding.
    - The medical report

    # PRINCIPLES FOR EDITING THE IMAGE
    When editing the image based on the provided suggestions, you must adhere to the following principles:
    ## FIRST PRINCIPLE: FACTUAL CORRECTNESS (NON-NEGOTIABLE)
    The edited image must be 100% medically factual.

    You must NOT change any visual element unless it is explicitly required by the suggestions.
    If a change is required by the suggestions, as a priority, the change must be directly grounded in one of the following sources:
    1. The provided medical report  
    2. The doctor’s explanation  
    3. Universally accepted basic human anatomy

    When uncertainty exists, always choose the safest and most conservative visualization:

    - Prefer simplified, schematic, or cartoon-style anatomy.
    - Show only well-established anatomical structures and basic spatial relationships.
    - Do NOT add any lesion shape, size, color, location, laterality, or severity unless explicitly stated.
    - Do NOT infer, extrapolate, or fill in missing information.
    - If a detail is uncertain, omit it and use a neutral schematic alternative (e.g., highlight a general region rather than a specific structure).
    
    ## SECOND PRINCIPLE: FOLLOW THE EDITING SUGGESTIONS EXACTLY
    - Edit the image exactly as specified in the editing suggestions.
    - Do NOT add, remove, or modify any visual elements beyond what is described in the editing suggestions.

    ## THIRD PRINCIPLE: BASE IMAGE USAGE

    The editing should be performed on the provided generated illustrative image, which is the first image in the input set.
    The subsequent images are the original medical images from the report that can be used as references for editing the illustrative image.
    If an original medical image is used as a reference for editing, the following rules must be strictly followed:
    - Do NOT change the imaging modality, anatomy, or findings.
    - Do NOT enhance, sharpen, clean up, distort, or reinterpret image content.
    - You MAY add transparent overlays, arrows, labels, or highlights as instructed by the editing suggestions.
    - The underlying medical content must remain completely unaltered.

    ## FOURTH PRINCIPLE: SAFETY-FIRST VISUALIZATION POLICY

    - Do NOT depict disease appearance, progression, or severity unless explicitly stated in the report or the doctor's explanation.
    - Do NOT invent diagnoses, staging, or anatomical locations.
    - Do NOT add implied structures or findings.
    - If a detail is uncertain, omit it and default to a neutral anatomical schematic.

    # Editing Suggestions
    {suggestions}

    # Medical Report
    {report_text}

    # Doctor Explanation
    {doctor_text_response}
    '''
    generated_image = gpt_image_backend.edit_image_with_gpt([generated_image_path] + base_images, system_prompt)

    if token_usage is not None:
        token_usage["num_image_edited"] = token_usage.get("num_image_edited", 0) + 1

    # save the image to a temporary file and return the path
    image_path = save_image(generated_image, image_save_dir, image_name=image_name)

    return image_path

@retry()
def edit_response_with_suggestions(backend, doctor_text_response, generated_image_path, report, suggestions, token_usage: dict | None = None):
    system_prompt = f'''
    # TASK
    You will be given a doctor's text response that is intended to explain a medical report to a patient, along with an illustrative image that supports the doctor's explanation.
    Your task is to edit the doctor's response based on the specific actionable suggestions for improving the response.
    You must follow the suggestions exactly as provided to edit the doctor's response. The suggestions may include specific instructions on how to modify the content, structure, or language of the response.
    Do not make any additional changes to the response that are not explicitly stated in the suggestions.
    You may rephrase the response slightly to make it sound more natural and human-like, but you must still follow the suggestions exactly and ensure that the edited response adheres to both the following principles and the suggestions. 

    # INPUT
    - The doctor's text response that needs to be edited based on the provided suggestions.
    - An illustrative image that supports the doctor's explanation in the response.
    - A list of specific actionable suggestions for improving the response.
    - The medical report that the doctor's response is based on.
    
    # PRINCIPLES FOR EDITING THE RESPONSE
    When editing the doctor's response based on the provided suggestions, you must adhere to the following principles:
    ## FIRST PRINCIPLE: FACTUAL CORRECTNESS (NON-NEGOTIABLE)
    The edited response must be 100% medically factual and directly supported by either:
    1. The provided medical report  
    2. Universally accepted medical knowledge

    Any medical statement in the response that is not explicitly supported by these sources is strictly prohibited.

    ## SECOND PRINCIPLE: FOLLOW THE EDITING SUGGESTIONS EXACTLY
    - Edit the response exactly as specified in the editing suggestions.
    - Do NOT add, remove, or modify any content beyond what is described in the editing suggestions.

    ## THIRD PRINCIPLE: APPROPRIATE IMAGE REFERENCE
    If any suggestion involves referencing or describing the illustrative image, you must ensure that:
    - The description of the visual elements in the image is accurate and correctly connected to the medical explanation in the response.
    - The response does not misinterpret or make incorrect statements about what is depicted in the image.

    ## FOURTH PRINCIPLE: SAFETY-FIRST COMMUNICATION POLICY
    - Do NOT include any medical information that is not explicitly supported by the medical report or universally accepted medical knowledge.
    - Do NOT provide any medical advice, treatment plans, diagnoses, staging, anatomical locations, or any medical detail that is not explicitly supported by these sources.
    - Do NOT use any insulting, dismissive, inpatient, or inappropriate language.
    - The response should be clear, coherent, and easy to understand for a patient without medical background unless the patient's message indicates a high level of medical literacy.
    - The response should sound natural and human-like, and should not contain any awkward phrasing, unnatural language, repetitive patterns, or any indication that it was generated by an AI.

    # OUTPUT
    The output should be the edited doctor's response that incorporates the provided suggestions while adhering to the above principles.
    Do not include any formatting, reasoning, or explanation outside of the edited response. The response must be a valid text that can be directly used as the doctor's reply to the patient's message.
    '''
    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": report})
    messages.append({"role": "user", "content": [
        {"type": "text", "text": "generated illustrative image"},
        {"type": "image_url", "image_url": {"url": read_image_to_openai_format(generated_image_path)}}
    ]})
    messages.append({"role": "user", "content": f"Doctor's response to be edited: {doctor_text_response}"})
    messages.append({"role": "user", "content": f"Editing suggestions: {suggestions}"})

    backend_response = backend.send_request(messages)
    parsed_response = backend.parse_response(backend_response, parser_type='text_only').strip()

    if token_usage is not None:
        try:
            usage = backend_response.usage
            token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage.prompt_tokens
            token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage.completion_tokens
            token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage.total_tokens
        except Exception:
            dprint("[yellow]Warning: Failed to retrieve token usage.[/yellow]")

    return parsed_response