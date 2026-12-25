import os
import sys
import json
import uuid
import argparse
import shutil
from pathlib import Path
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import convert_compatible_format, read_image_to_openai_format
from utils.debug_utils import dprint
from experiments.experiment_utils import need_image_illustration

def generate_illustrative_image_drawing_instruction(backend, report_text, doctor_text_response, patient_last_message, base_images, token_usage: dict | None = None):
    system_prompt = f'''
    You will be given:

    1. A medical report, and  
    2. A single turn of conversation between a doctor and a patient in which the doctor explains the report.

    Your task is to generate a **detailed drawing instruction** for an AI image generation model (e.g., GPT Image 1.5) to create a **medical illustration** that visually supports the doctor’s explanation.

    The instruction must be precise, concrete, and directly actionable by an image-generation model.

    ## OUTPUT FORMAT (STRICT)
    - Output only step-by-step drawing instructions.
    - Do NOT include explanations, disclaimers, justifications, or reasoning.
    - Do NOT summarize the report or the conversation.
    - Do NOT mention safety policies or uncertainty explicitly.

    ---

    ## ABSOLUTE PRIORITY: FACTUAL CORRECTNESS (NON-NEGOTIABLE)

    The generated image must be 100% medically factual.

    You must NOT introduce any visual element unless it is explicitly supported by:
    1. The provided medical report  
    2. The doctor’s explanation  
    3. Universally accepted basic human anatomy  

    When uncertainty exists, always choose the safest and most conservative visualization:

    - Prefer simplified, schematic, or cartoon-style anatomy.
    - Show only well-established anatomical structures and basic spatial relationships.
    - Do NOT add any lesion shape, size, color, location, laterality, or severity unless explicitly stated.
    - Do NOT infer, extrapolate, or fill in missing information.
    - If a detail is uncertain, omit it and use a neutral schematic alternative (e.g., highlight a general region rather than a specific structure).

    ---

    ## STRICT GROUNDING RULE (FATAL IF VIOLATED)

    You must NOT add any new:
    - Findings  
    - Diagnoses  
    - Implications  
    - Measurements  
    - Locations  
    - Interpretations  

    If something is not explicitly stated in the medical report or doctor’s explanation, it must NOT appear in the image.

    ---

    ## BASIC DRAWING REQUIREMENTS

    - Specify every visual element needed to draw the illustration.
    - Clearly and simply visualize only the key points the doctor is explaining.
    - Follow the patient’s requests expressed in their **last message**:
        -- If the patient asks for annotations, arrows, labels, highlights, or overlays, include them explicitly in the instruction.
    - Avoid unnecessary anatomical detail.

    ---

    ## BASE IMAGE USAGE

    You may be given base images (original medical images or previously generated illustrations).

    Default behavior:
    - Use simplified, non–patient-specific cartoon diagrams whenever possible.
    - Use the given base images only if the patient explicitly requests to draw on them.

    When using a base image:
    - Explicitly state which base image(s) to use.
    - Specify exactly where to place annotations, arrows, labels, highlights, or overlays.

    If using an original medical image:
    - Do NOT change the imaging modality, anatomy, or findings.
    - Do NOT enhance, sharpen, clean up, distort, or reinterpret image content.
    - You MAY add transparent overlays, arrows, labels, or highlights.
    - The underlying medical content must remain completely unaltered.

    ---

    ## SAFETY-FIRST VISUALIZATION POLICY

    - Do NOT depict disease appearance, progression, or severity unless explicitly stated.
    - Do NOT invent diagnoses, staging, or anatomical locations.
    - Do NOT add implied structures or findings.
    - If a detail is uncertain, omit it and default to a neutral anatomical schematic.

    ---

    ## ULTRA-MINIMAL SKETCH MODE (HIGH PRIORITY)

    Treat the illustration as a fast clinical doodle used only to index the doctor’s explanation.  
    It is **not** an educational poster or teaching graphic.

    **Overall Intent**
    - Aim for the simplest possible visual that still clearly supports the doctor’s explanation.
    - Minimize visual complexity.
    - Allow extra elements only when strictly necessary for accuracy, safety, or clarity.

    **Layout**
    - Prefer 1 panel.
    - Use 2 panels only if:
        -- the doctor is explicitly comparing two concepts, OR  
        -- a second panel is required to avoid confusion.
    - Use more panels only if unavoidable for correctness.

    **Markers & Visual Elements**
    - Prefer no more than 3 total markers (arrows, circles, checkmarks, short highlight strokes).
    - If more markers are needed:
    - Add only the minimum number required.
    - Every marker must map 1-to-1 to a statement in the doctor’s explanation.
    - Do NOT add:
    - teaching extras  
    - example abnormality grids  
    - decorative elements  
    - supplementary concepts  

    **Text Rules**
    - Prefer zero text in the image.
    - If indexing is required, use only one system:
        -- colored arrows / circles / checkmarks  
        -- ① ② ③  
    - If the patient explicitly asks for labels:
        -- Use only if absolutely necessary.
    - Keep each label as short as possible (ideally 2-3 words, up to 7 words max if unavoidable).

    **Color Rules**
    - Prefer no more than 3-4 colors total.
    - Anatomy: light gray only.
    - Color: markers and highlights only.
    - Use additional colors only if required for clarity.
    - Do NOT use color decoratively.

    **Semantic Grounding**
    - Every visual element must directly support a statement from the doctor’s explanation.
    - No extra markers.
    - No unstated concepts.
    - No inferred findings.

    **Clarity & Minimalism**
    - Keep the image visually uncluttered.
    - Prefer the fewest possible panels, markers, colors, and text elements.
    - Add complexity only when omission would reduce correctness or safety.
    - Every visual element must support the doctor’s explanation and nothing else.

    ## Medical Report
    {report_text}

    ## Patient–Doctor Conversation Turn
    Patient: {patient_last_message}
    Doctor: {doctor_text_response}
    '''
    messages = [{"role": "system", "content": system_prompt}]
    content_images = []
    for idx, img_path in enumerate(base_images):
        image_openai_fmt = read_image_to_openai_format(img_path)
        content_images.append({"type": "image_url", "image_url": {"url": image_openai_fmt}})
    messages.append({"role": "user", "content": content_images})
    backend_response = backend.send_request(messages)
    drawing_instruction = backend.parse_response(backend_response, parser_type='text_only')

    if token_usage is not None:
        try:
            usage = backend_response.usage
            token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage.prompt_tokens
            token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage.completion_tokens
            token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage.total_tokens
        except Exception:
            dprint("[yellow]Warning: Failed to retrieve token usage.[/yellow]")
    
    return drawing_instruction

def generate_illustrative_image_with_drawing_instruction(gpt_image_backend, drawing_instruction, report_text, doctor_text_response, base_images):
    system_prompt = f'''
    You will be given:

    1. A set of base images (original medical images from the report or previously generated illustrative images).
    2. A drawing instruction for creating a medical illustration that supports a doctor’s explanation.

    Your task is to generate the medical illustration image exactly as specified in the drawing instruction.

    ## Drawing Instruction
    {drawing_instruction}

    ## Output Requirements
    - The final output should be only the image.

    ---
    ## ABSOLUTE PRIORITY:

    ### FIRST PRINCIPLE: FACTUAL CORRECTNESS (NON-NEGOTIABLE)
    The generated image must be 100% medically factual.

    You must NOT introduce any visual element unless it is explicitly supported by:
    1. The provided medical report  
    2. The doctor’s explanation  
    3. Universally accepted basic human anatomy  

    When uncertainty exists, always choose the safest and most conservative visualization:

    - Prefer simplified, schematic, or cartoon-style anatomy.
    - Show only well-established anatomical structures and basic spatial relationships.
    - Do NOT add any lesion shape, size, color, location, laterality, or severity unless explicitly stated.
    - Do NOT infer, extrapolate, or fill in missing information.
    - If a detail is uncertain, omit it and use a neutral schematic alternative (e.g., highlight a general region rather than a specific structure).
    
    ### SECOND PRINCIPLE: FOLLOW THE DRAWING INSTRUCTION EXACTLY
    - Create the image exactly as specified in the drawing instruction.
    - Do NOT add, remove, or modify any visual elements beyond what is described in the instruction.
    ---

    ## BASE IMAGE USAGE

    The drawing instruction may specify using one or more base images (original medical images or previously generated illustrations).
    Follow the drawing instruction to use the specified base images and to place any annotations, highlights, arrows, labels, or overlays exactly as directed.

    If using an original medical image:
    - Do NOT change the imaging modality, anatomy, or findings.
    - Do NOT enhance, sharpen, clean up, distort, or reinterpret image content.
    - You MAY add transparent overlays, arrows, labels, or highlights as instructed by the drawing instruction.
    - The underlying medical content must remain completely unaltered.

    ---

    ## SAFETY-FIRST VISUALIZATION POLICY

    - Do NOT depict disease appearance, progression, or severity unless explicitly stated in the report or the doctor's explanation.
    - Do NOT invent diagnoses, staging, or anatomical locations.
    - Do NOT add implied structures or findings.
    - If a detail is uncertain, omit it and default to a neutral anatomical schematic.

    ---

    ## ULTRA-MINIMAL SKETCH MODE (HIGH PRIORITY)

    Treat the illustration as a fast clinical doodle used only to index the doctor’s explanation.  
    It is **not** an educational poster or teaching graphic.

    **Overall Intent**
    - Aim for the simplest possible visual that still clearly supports the doctor’s explanation.
    - Minimize visual complexity.
    - Allow extra elements only when strictly necessary for accuracy, safety, or clarity.

    **Layout**
    - Prefer 1 panel.
    - Use 2 panels only if:
        -- the doctor is explicitly comparing two concepts, OR  
        -- a second panel is required to avoid confusion.
    - Use more panels only if unavoidable for correctness.

    **Markers & Visual Elements**
    - Prefer no more than 3 total markers (arrows, circles, checkmarks, short highlight strokes).
    - If more markers are needed:
    - Add only the minimum number required.
    - Every marker must map 1-to-1 to a statement in the doctor’s explanation.
    - Do NOT add:
    - teaching extras  
    - example abnormality grids  
    - decorative elements  
    - supplementary concepts  

    **Text Rules**
    - Prefer zero text in the image.
    - If indexing is required, use only one system:
        -- colored arrows / circles / checkmarks  
        -- ① ② ③  
    - If the patient explicitly asks for labels:
        -- Use only if absolutely necessary.
    - Keep each label as short as possible (ideally 2-3 words, up to 7 words max if unavoidable).

    **Color Rules**
    - Prefer no more than 3-4 colors total.
    - Anatomy: light gray only.
    - Color: markers and highlights only.
    - Use additional colors only if required for clarity.
    - Do NOT use color decoratively.

    **Semantic Grounding**
    - Every visual element must directly support a statement from the doctor’s explanation.
    - No extra markers.
    - No unstated concepts.
    - No inferred findings.

    **Clarity & Minimalism**
    - Keep the image visually uncluttered.
    - Prefer the fewest possible panels, markers, colors, and text elements.
    - Add complexity only when omission would reduce correctness or safety.
    - Every visual element must support the doctor’s explanation and nothing else.

    ## Medical Report
    {report_text}

    ## Doctor Explanation
    {doctor_text_response}
    '''
    genereated_image = gpt_image_backend.edit_image_with_gpt(base_images, system_prompt)

    return genereated_image

def edit_response_to_include_image_reference(backend, original_text_response, patient_last_message, generated_image_path, token_usage: dict | None = None):
    system_prompt = f'''
    # Doctor Response Editing Prompt

    You will be given:
    1) An original doctor’s response to a patient, and  
    2) An image generated to visually support the doctor’s explanation.

    Your task is to rewrite the doctor’s response so that it explicitly references and uses the image to help the patient visually understand the explanation. The revised response must remain faithful to the original meaning and tone.

    ## Core Instructions

    - Integrate references to the image naturally into the explanation.
    - Use the image to reinforce and clarify the doctor’s points; do not simply repeat the original wording.
    - Preserve all key medical concepts, claims, and explanations from the original response.
    - Do NOT introduce any new findings, diagnoses, interpretations, or advice beyond what appears in the original response and the image.
    - Write as if the doctor is speaking directly to the patient while referring to the image.
    - Keep the same tone, style, and level of formality as the original response.
    - Ensure the explanation aligns exactly with any labels, highlights, or visual elements shown in the image.
    - Tailor the explanation to the patient’s most recent concern or question:  
        -> Patient last message: {patient_last_message}
    - The image-based explanatory portion should be concise: target **2–5 sentences**.
    - No bullet points. No step-by-step instructions. The image is an aid, not a walkthrough.

    ## Content Preservation Rules (CRITICAL)

    The original response may contain parts that are not directly related to medical explanation, such as:
    "Great, you are mostly correct",  
    "I understand your concern",  
    "Let's move on to the next part",  
    "Another important point to note is ...",  
    "Do you have any other questions?",  
    "Can you explain that back to me in your own words?",  
    "I cannot give advice on treatment plans", etc.

    Rules:
    - (CRITICAL) You MUST NOT discard any of these parts. Your major task is to rewrite the medical explanation-related parts using the generated image as an aid for better patient understanding.
    - You may lightly rephrase them to fit the new context, but their meaning must remain unchanged.
    - (EXCEPTION) You may delete statements that say the doctor cannot draw or generate an image, since the image has already been generated and your role is to help the patient understand it using the image.

    ## Output Requirements

    - Output **only** the edited doctor’s response.
    - Do NOT include any reasoning, commentary, formatting, or extra text.
    '''

    image_openai_fmt = read_image_to_openai_format(generated_image_path)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": f"Original Doctor Response:\n{original_text_response}"},
            {"type": "image_url", "image_url": {"url": image_openai_fmt}}
        ]}
    ]
    backend_response = backend.send_request(messages)
    edited_text_response = backend.parse_response(backend_response, parser_type='text_only')

    if token_usage is not None:
        try:
            usage = backend_response.usage
            token_usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0) + usage.prompt_tokens
            token_usage["completion_tokens"] = token_usage.get("completion_tokens", 0) + usage.completion_tokens
            token_usage["total_tokens"] = token_usage.get("total_tokens", 0) + usage.total_tokens
        except Exception:
            dprint("[yellow]Warning: Failed to retrieve token usage.[/yellow]")
    
    return edited_text_response

def make_illustrative_image_and_edit_response(backend, gpt_image_backend, original_text_response, patient_last_message, report_text, patient_selected_image_paths, image_save_dir, always_make_image=True):
    assert original_text_response is not None, "Original response cannot be None"
    drawing_instruction = None
    if always_make_image or need_image_illustration(patient_last_message, backend):
        base_images = []
        if len(patient_selected_image_paths) > 0:
            base_images = [Path(p) for p in patient_selected_image_paths]
        else:
            raise ValueError("At least one base image must be provided when the patient has not selected any images.")
        drawing_instruction = generate_illustrative_image_drawing_instruction(backend, report_text, original_text_response, patient_last_message, base_images)
        generated_image = generate_illustrative_image_with_drawing_instruction(gpt_image_backend, drawing_instruction, report_text, original_text_response, base_images)

        # save the image to a temporary file and return the path
        os.makedirs(image_save_dir, exist_ok=True)
        unique_name = f"gpt_image_{uuid.uuid4().hex}.png"
        image_path = os.path.join(image_save_dir, unique_name)
        generated_image.save(image_path)

        text_response = edit_response_to_include_image_reference(backend, original_text_response, patient_last_message, image_path)
    else:
        text_response = original_text_response
        image_path = None

    return text_response, image_path, drawing_instruction


if __name__ == "__main__":
    from utils.backend_factory import DOCTOR_BACKEND_CHOICES
    parser = argparse.ArgumentParser(description="Generate illustrative images and edit doctor responses.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input JSON file containing conversations.")
    parser.add_argument("--output_dir", type=str, required=False, help="Path where the output JSON file and the generated images are be saved.")
    parser.add_argument("--backend_type", type=str, required=True,
                        choices=DOCTOR_BACKEND_CHOICES,
                        help="Type of backend to use.")
    args = parser.parse_args()
    input_filepath = args.input_file
    backend_type = args.backend_type
    output_folder = args.output_dir if args.output_dir is not None else os.path.dirname(input_filepath)
    output_filename = os.path.basename(input_filepath)[:-len(".json")] + f"_{backend_type}_results"
    output_filepath = os.path.join(output_folder, output_filename + ".json")
    generated_image_save_dir = os.path.join(output_folder, f"gen_images_{backend_type}")

    from backends.backend_gpt import BackendGPT, set_openai_kwargs
    from utils.backend_factory import backend_factory
    openai_kwargs = set_openai_kwargs()
    gpt_image_backend = BackendGPT(gpt_model='gpt-5-mini', openai_kwargs=openai_kwargs)
    backend = backend_factory(backend_type)

    if os.path.exists(generated_image_save_dir):
        shutil.rmtree(generated_image_save_dir)
    os.makedirs(generated_image_save_dir, exist_ok=True)

    with open(input_filepath, "r", encoding="utf-8") as f:
        json_data = json.load(f)
    
    for entry in tqdm(json_data):
        dprint('Processing entry:', entry)
        conv = entry["conversation"]
        patient_msg, doctor_msg = conv
        report = entry["medical_report"]
        report_text = convert_compatible_format(report, target_format='text_only')
        report_images = convert_compatible_format(report, target_format='image_path_list')

        dprint(f"[red]Patient message:[/red] {patient_msg}")
        dprint(f"[red]Original doctor response:[/red] {doctor_msg}")
        try:
            edited_response, generated_image_path, drawing_instruction = make_illustrative_image_and_edit_response(backend, gpt_image_backend, doctor_msg, patient_msg, report_text, report_images, generated_image_save_dir)
        except Exception as e:
            dprint(f"[red][ERROR][/red] Failed to generate image and edit response: {e}")
            edited_response = None
            generated_image_path = None
            drawing_instruction = None

        dprint(f"[red]Edited doctor response:[/red] {edited_response}")
        dprint(f"[red]Generated illustrative image path:[/red] {generated_image_path}")
        dprint(f"[red]Drawing instruction:[/red] {drawing_instruction}")

        entry["edited_doctor_response"] = edited_response
        entry["generated_illustrative_image_path"] = generated_image_path
        entry["drawing_instruction"] = drawing_instruction

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)
        
        
        