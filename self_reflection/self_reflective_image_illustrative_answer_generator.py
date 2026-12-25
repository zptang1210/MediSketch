import os
import sys
import time
import json
import uuid
import argparse
import shutil
import traceback
from tqdm import tqdm
from pathvalidate import sanitize_filename

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.data_utils import convert_compatible_format
from utils.debug_utils import dprint
from utils.backend_factory import backend_factory, DOCTOR_BACKEND_CHOICES
from self_reflection.self_reflection_utils import output_criticism, save_results_to_markdown, gpt_image_backend
from self_reflection.editor import edit_image_with_suggestions, edit_response_with_suggestions, edit_response_to_include_image_reference
from self_reflection.critic import criticize_response, CRITIC_BACKEND_CHOICES, DEFAULT_CRITIC_BACKEND
from self_reflection.generate_doctor_response import generate_doctor_text_response, make_illustrative_image
from judge.judge_response_by_scoring import judge_response_by_scoring
from judge.judge_response_by_comparison import judge_response_by_comparison
from judge.judge_utils import output_judgement

def make_illustrative_image_with_self_reflection(backend, gpt_image_backend, critic_backend, original_text_response, patient_last_message, report, image_save_dir, 
                                                 max_attempts=5, judge_type=None, judge_backend=None, max_edit_image_attempts_before_failure=3, critic_is_editor=True):
    # sanity check for judge
    assert judge_type in [None, "scoring", "comparison"], "Invalid judge_type. Must be either None, 'scoring', or 'comparison'."
    if judge_type is not None:
        assert judge_backend is not None, "Judge backend must be provided if judge_type is specified."

    if critic_is_editor:
        # The critic not only provides suggestions for improvement but also directly edits the image and response based on the suggestions. (Note that the image editing tool is actually gpt-image-1.5.)
        editor_image_editing_backend = gpt_image_backend
        editor_backend = critic_backend
    else:
        # The backend generates the initial image and response, and edit the image and response based on the critic's suggestions. (Note that the image editing tool is actually gpt-image-1.5.)
        editor_image_editing_backend = gpt_image_backend
        editor_backend = backend

    report_text = convert_compatible_format(report, target_format='text_only')
    report_images = convert_compatible_format(report, target_format='image_path_list')

    history = []
    critic_results = None
    prev_image_path, prev_response = None, None
    gen_image_path, edited_response = None, None
    critique_passed = False
    best_gen_image, best_response, best_attempt = None, None, None
    edit_image_count = 0
    image_name_uuid = uuid.uuid4().hex  # Generate a unique identifier for the image name
    for attempt in range(max_attempts):
        dprint(f"[blue]Attempt #{attempt}...[/blue]")
        image_name = f"gpt_image_{image_name_uuid}_attempt_{attempt}"

        # * The action to take in the current attempt is determined by the critic's judgement from the previous attempt.
        # * If it's the first attempt (attempt == 0) or if the number of continuous edit_image attempts has exceeded the maximum allowed, we will generate a new image and response from scratch.
        # * Otherwise, we will follow the critic's suggestion to either edit the image or edit the response.
        action = critic_results["judgement"] if critic_results is not None else "initial_generation"
        token_usage_for_edition = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_image_edited": 0} # track token usage in image generation and response editing
        if action == 'initial_generation' or edit_image_count >= max_edit_image_attempts_before_failure:
            info_msg = "Generating image and response from scratch..." if action == 'initial_generation' else f"Edit image attempts ({edit_image_count}) exceeded the maximum allowed ({max_edit_image_attempts_before_failure}). Generating image and response from scratch..."
            dprint(f"[yellow]{info_msg}[/yellow]")
            if edit_image_count >= max_edit_image_attempts_before_failure:
                edit_image_count = 0 # reset the edit image count if generating from scratch
                action = "initial_generation" # * reset action to initial_generation if generating from scratch due to exceeding max edit image attempts

            prev_image_path, prev_response = None, None # previous image and response are fully discarded or do not exist in the first attempt
            gen_image_path, drawing_instruction = make_illustrative_image(backend, gpt_image_backend, original_text_response, patient_last_message, report_text, report_images, image_save_dir, image_name=image_name, token_usage=token_usage_for_edition)
            edited_response = edit_response_to_include_image_reference(backend, original_text_response, patient_last_message, gen_image_path, token_usage=token_usage_for_edition)
        elif action == "edit_image":
            dprint(f"Editing the generated image based on the suggestions...")
            assert 'suggestions' in critic_results, "Suggestions must be provided for editing the image."
            prev_image_path, prev_response = gen_image_path, edited_response
            gen_image_path = edit_image_with_suggestions(editor_image_editing_backend, gen_image_path, critic_results["suggestions"], report_text, report_images, original_text_response, image_save_dir, image_name=image_name, token_usage=token_usage_for_edition)
            edited_response = edit_response_to_include_image_reference(editor_backend, original_text_response, patient_last_message, gen_image_path, token_usage=token_usage_for_edition)
        elif action == "edit_response":
            dprint(f"Editing the doctor's response based on the suggestions...")
            assert 'suggestions' in critic_results, "Suggestions must be provided for editing the response."
            prev_image_path, prev_response = gen_image_path, edited_response
            edited_response = edit_response_with_suggestions(editor_backend, edited_response, gen_image_path, report, critic_results["suggestions"], token_usage=token_usage_for_edition)
        else:
            raise ValueError(f"Invalid judgement value in critic results: {critic_results['judgement']}")

        dprint(f"[blue]Image path: {gen_image_path}\n[/blue]")
        dprint(f"[blue]Edited response:[/blue] {edited_response}\n")

        # * critique the generated image and the edited response
        token_usage_for_criticism = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_image_edited": 0} # track token usage in criticism
        critic_results = criticize_response(critic_backend, gen_image_path, edited_response, patient_last_message, report, include_total_score=True, token_usage=token_usage_for_criticism)
        output_criticism(critic_results)
        # dprint(f"[blue]Critic results:[/blue] {critic_results}")

        # * update the number of continuous edit_image attempts if the judgement is "edit_image", otherwise reset it
        # * notice that this is the new critic_results after the current attempt's generation/editing, which will determine the action for the next attempt
        if critic_results["judgement"] == "edit_image":
            edit_image_count += 1
        else:
            edit_image_count = 0

        # * judge the generated image and the edited response
        judge_results = None
        if judge_type is not None:
            if judge_type == "scoring":
                # * judge by scoring
                judge_results = judge_response_by_scoring(judge_backend, gen_image_path, edited_response, patient_last_message, report)
                output_judgement(judge_results, mode="scoring")
            elif judge_type == "comparison":
                # * judge by comparison
                if prev_image_path is not None and prev_response is not None:
                    judge_results = judge_response_by_comparison(judge_backend, gen_image_path, edited_response, prev_image_path, prev_response, patient_last_message, report)
                    output_judgement(judge_results, mode="comparison")
                else:
                    dprint(f"[yellow]No previous image or response to compare with. Skipping comparison judgement for this attempt.[/yellow]")
                    judge_results = None
            else:
                raise ValueError(f"Invalid judge_type: {judge_type}. Must be either 'scoring' or 'comparison'.")
        
        # * ledger for this attempt
        cost_ledger = {
            "edition": token_usage_for_edition,
            "criticism": token_usage_for_criticism,
        }

        history.append({
            "attempt": attempt,
            'action': action,
            "prev_image_path": prev_image_path,
            "prev_response": prev_response,
            "gen_image_path": gen_image_path,
            "edited_response": edited_response,
            "critic_results": critic_results,
            "judge_results": judge_results,
            "judge_type": judge_type,
            "cost" : cost_ledger,
        })
        if critic_results["judgement"] == "pass":
            dprint(f"[green]Pass![/green]")
            critique_passed = True
            best_gen_image = gen_image_path
            best_response = edited_response
            best_attempt = attempt
            break

    if not critique_passed:
        dprint(f"[red]Maximum attempts ({max_attempts}) exceeded. Aborting self-reflection process. Trying to find the attempt with the highest critic score...[/red]")
        valid = [(h["critic_results"].get("total_score", float("-inf")), h) for h in history if h.get("critic_results") is not None]
        if valid:
            best_score, best_entry = max(valid, key=lambda x: x[0])
            best_attempt = best_entry['attempt']
            best_gen_image = best_entry["gen_image_path"]
            best_response = best_entry["edited_response"]
            dprint(f"[yellow]Best attempt: #{best_attempt} with critic score {best_score}[/yellow]")
        else:
            best_gen_image = None
            best_response = None
            best_attempt = None
    else:
        dprint(f"[green]Successfully self-reflected and generated illustrative image and edited response.[/green]")

    logs = {"history": history,
            "critique_passed": critique_passed,
            "best_attempt": best_attempt}

    return best_gen_image, best_response, logs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate illustrative images and edit doctor responses in a self-reflection process.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input JSON file containing conversations.")
    parser.add_argument("--output_dir", type=str, required=False, default=None, help="Path where the output JSON file and the generated images are be saved.")
    parser.add_argument("--backend_type", type=str, required=True,
                        choices=DOCTOR_BACKEND_CHOICES,
                        help="Type of backend to use for making drawing instructions for illustrative images and editing responses. Notice that the backend for generating images is fixed to gpt-image-1.5.")
    parser.add_argument("--critic_backend_type", type=str, required=False,
                        choices=CRITIC_BACKEND_CHOICES, default=DEFAULT_CRITIC_BACKEND,
                        help="Type of backend to use for critiquing the quality of the generated image and response and making suggestions for improvement. If not specified, the default critic backend will be used.")
    parser.add_argument("--judge_type", type=str, required=False, default=None, choices=["scoring", "comparison"], 
                        help="Type of judgement to make on the generated image and response. If not specified, no judgement will be made. If 'scoring' is selected, the judge will provide a score for the quality of the generated image and response. If 'comparison' is selected, the judge will compare the current generated image and response with the previous attempt's image and response and determine which one is better.")
    parser.add_argument("--judge_backend_type", type=str, required=False,
                        choices=['gpt-5', 'gpt-5.1', 'gpt-5.2', 'gpt-5.4'], default='gpt-5.1',
                        help="Type of backend to use for judging the quality of the generated image and edited response. If not specified, gpt-5.1 will be used as the default judge backend.")
    parser.add_argument("--use_input_doctor_response", action='store_true', help="Whether to use the input doctor response as the initial response. If not set, the initial text response will be regenerated instead of using the one from the input Json file.")
    parser.add_argument("--max_attempts", type=int, required=False, default=6, help="Maximum number of attempts for the self-reflection process. If not specified, the default value is 5.")
    parser.add_argument("--max_edit_image_attempts_before_failure", type=int, required=False, default=3, help="Maximum number of continuous edit_image attempts before fully discarding the current draft and regenerating a new one. If not specified, the default value is 3.")
    parser.add_argument("--critic_makes_suggestions_only", action='store_true', help="Whether the critic will only make suggestions for improvement without directly editing the image and response. If set, the backend specified by --backend_type will be responsible for editing the image and response based on the critic's suggestions. If not set, the critic will directly edit the image and response based on its suggestions. Notice that the image editing tool is actually gpt-image-1.5 regardless of whether the critic directly edits the image or only makes suggestions.")
    args = parser.parse_args()

    backend_type = args.backend_type
    critic_backend_type = args.critic_backend_type
    judge_type = args.judge_type
    judge_backend_type = args.judge_backend_type
    flag_use_input_doctor_response = args.use_input_doctor_response
    max_attempts = args.max_attempts
    max_edit_image_attempts_before_failure = args.max_edit_image_attempts_before_failure
    flag_critic_is_editor = (not args.critic_makes_suggestions_only)
    input_filepath = args.input_file
    if args.output_dir is not None:
        output_folder = args.output_dir
    else:
        output_fname = f"output_self_refinement_{backend_type}_{critic_backend_type}_{judge_type}_{judge_backend_type}_{flag_use_input_doctor_response}_{sanitize_filename(os.path.basename(input_filepath))}{'_critic_is_editor' if flag_critic_is_editor else ''}_{time.time()}"
        output_folder = os.path.join(os.path.dirname(input_filepath), output_fname)
    output_filename = os.path.basename(input_filepath)[:-len(".json")] + f"_{backend_type}_results"
    output_filepath = os.path.join(output_folder, output_filename + ".json")
    generated_image_save_dir = os.path.join(output_folder, f"gen_images")
    assert max_edit_image_attempts_before_failure < max_attempts, "max_edit_image_attempts_before_failure must be less than max_attempts."

    backend = backend_factory(backend_type)
    critic_backend = backend_factory(critic_backend_type)
    judge_backend = backend_factory(judge_backend_type) if judge_type is not None else None

    if os.path.exists(generated_image_save_dir):
        shutil.rmtree(generated_image_save_dir)
    os.makedirs(generated_image_save_dir, exist_ok=True)

    with open(input_filepath, "r", encoding="utf-8") as f:
        json_data = json.load(f)
    
    with open(os.path.join(output_folder, "args.json"), "w", encoding="utf-8") as f:
        args_dict = vars(args)
        args_dict["_strategy"] = "self_reflection"
        args_dict["_command_line"] = " ".join(sys.argv)
        json.dump(args_dict, f, indent=2)
    
    for idx, entry in enumerate(tqdm(json_data)):
        dprint('Processing entry:', entry)
        conv = entry["conversation"]
        patient_msg, doctor_msg = conv # conversation between patient (Question) and doctor (Answer).
        report = entry["medical_report"]

        try:
            if not flag_use_input_doctor_response:
                dprint(f"Regenerating initial doctor text response...")
                doctor_msg = generate_doctor_text_response(backend, backend_type, patient_msg, report)
                dprint(f"[blue]Regenerated doctor response:[/blue] {doctor_msg}")

            generated_image_path, edited_response, logs = make_illustrative_image_with_self_reflection(backend, gpt_image_backend, critic_backend, doctor_msg, patient_msg, report, generated_image_save_dir, max_attempts=max_attempts, judge_type=judge_type, judge_backend=judge_backend, max_edit_image_attempts_before_failure=max_edit_image_attempts_before_failure, critic_is_editor=flag_critic_is_editor)
        except Exception as e:
            dprint(f"[red][ERROR][/red] Failed for case #{idx}: {e}")
            traceback.print_exc()
            edited_response = None
            generated_image_path = None
            if not flag_use_input_doctor_response: doctor_msg = None
            logs = {"history": None,
                    "critique_passed": None,
                    "best_attempt": None}

        entry["critique_passed"] = logs["critique_passed"]
        entry["best_attempt"] = logs["best_attempt"]
        entry["edited_doctor_response"] = edited_response
        entry["generated_illustrative_image_path"] = generated_image_path
        entry["self_reflection_history"] = logs["history"]
        if not flag_use_input_doctor_response:
            entry["conversation"][1] = doctor_msg # update the conversation with the regenerated doctor response

        save_results_to_markdown(report, logs, patient_msg, doctor_msg, save_path=os.path.join(output_folder, f"self_reflection_process_{idx}.md"), format="self_reflection")
        with open(os.path.join(output_folder, f"self_reflection_process_{idx}.json"), "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        
        