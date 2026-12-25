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
from self_reflection.self_reflection_utils import save_results_to_markdown, gpt_image_backend
from self_reflection.generate_doctor_response import generate_doctor_text_response, make_illustrative_image
from self_reflection.editor import edit_response_to_include_image_reference
from self_reflection.critic import CRITIC_BACKEND_CHOICES, DEFAULT_CRITIC_BACKEND
from judge.judge_response_by_scoring import judge_response_by_scoring
from judge.judge_drawing_instructions_by_scoring import judge_drawing_instructions_by_scoring
from judge.judge_utils import output_judgement

def make_illustrative_image_with_bestOfN(backend, gpt_image_backend, critic_backend, original_text_response, patient_last_message, report, image_save_dir, num_candidates=5, critic_type='scoring', judge_backend=None):
    assert critic_type in ["scoring", "comparison"], "Invalid critic type. Supported critic types are 'scoring' and 'comparison'."
    assert critic_type == "scoring", "Currently only 'scoring' critic type is supported in best-of-N strategy." # TODO: add support for 'comparison' critic type in best-of-N strategy.

    report_text = convert_compatible_format(report, target_format='text_only')
    report_images = convert_compatible_format(report, target_format='image_path_list')

    candidates = []
    image_name_uuid = uuid.uuid4().hex  # Generate a unique identifier for the image name
    for candidate_idx in range(num_candidates):
        dprint(f"[blue]Candidate #{candidate_idx}...[/blue]")
        image_name = f"gpt_image_{image_name_uuid}_candidate_{candidate_idx}"

        # generate image and edit response
        token_usage_for_edition = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_image_edited": 0} # track token usage in edition
        gen_image_path, drawing_instruction = make_illustrative_image(backend, gpt_image_backend, original_text_response, patient_last_message, report_text, report_images, image_save_dir, image_name=image_name, token_usage=token_usage_for_edition)
        edited_response = edit_response_to_include_image_reference(backend, original_text_response, patient_last_message, gen_image_path, token_usage=token_usage_for_edition)
        dprint(f"[blue]Image path:[/blue] {gen_image_path}\n")
        dprint(f"[blue]Edited response:[/blue] {edited_response}\n")

        # critique
        token_usage_for_criticism = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_image_edited": 0} # track token usage in criticism
        if critic_type == "scoring":
            # * criticize the generated image and edited response by scoring. We use the judge function for scoring here but using the critic_backend as the backend for the critic.
            critic_results = judge_response_by_scoring(critic_backend, gen_image_path, edited_response, patient_last_message, report, token_usage=token_usage_for_criticism)
            dprint(f"[blue]Critic results:[/blue]")
            output_judgement(critic_results, mode="scoring")            
        else:
            raise NotImplementedError("Currently only 'scoring' critic type is supported in best-of-N strategy.") # TODO: add support for 'comparison' critic type in best-of-N strategy.
        
        judge_results = None
        if judge_backend is not None:
            # * only judge_by_scoring is supported
            judge_results = judge_response_by_scoring(judge_backend, gen_image_path, edited_response, patient_last_message, report)
            dprint(f"[blue]Judge results:[/blue]")
            output_judgement(judge_results, mode="scoring")

        # * ledger for this attempt
        cost_ledger = {
            "edition": token_usage_for_edition,
            "criticism": token_usage_for_criticism,
        }

        candidates.append({
            "id": candidate_idx,
            "gen_image_path": gen_image_path,
            "edited_response": edited_response,
            "drawing_instruction": drawing_instruction,
            "critic_type": critic_type,
            "critic_results": critic_results,
            "judge_results": judge_results,
            "cost" : cost_ledger,
            "rank" : None
        })

    if critic_type == 'scoring':
        # select the candidate with the best score based on critic results
        # rank candidates by judge score (higher is better)
        scored_indices = []
        for idx, cand in enumerate(candidates):
            judge_res = cand.get("critic_results")
            score = judge_res.get("total_score") if judge_res is not None else float("-inf")
            scored_indices.append((idx, score))

        scored_indices.sort(key=lambda x: x[1], reverse=True)

        # assign rank: 1 is best
        for rank, (idx, _) in enumerate(scored_indices, start=1):
            candidates[idx]["rank"] = rank

        # check for tie at the top score; break tie using drawing instruction score
        top_score = scored_indices[0][1]
        tied_indices = [idx for idx, score in scored_indices if score == top_score]

        if len(tied_indices) > 1:
            dprint(f"[yellow]Tie detected among {len(tied_indices)} candidates (score={top_score}). Breaking tie via drawing instruction scoring...[/yellow]")
            token_usage_for_tiebreak = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            drawing_scores = {}
            for idx in tied_indices:
                cand = candidates[idx]
                di_judge_results = judge_drawing_instructions_by_scoring(
                    critic_backend,
                    cand["drawing_instruction"],
                    report,
                    original_text_response,
                    patient_last_message,
                    token_usage=token_usage_for_tiebreak,
                )
                drawing_scores[idx] = di_judge_results.get("total_score") if di_judge_results is not None else float("-inf")
                cand["drawing_instruction_judge_results"] = di_judge_results # TODO: should have named it "drawing_instruction_critic_results", but it's too late to change now. Will fix in the future.

            # Re-rank tied candidates by drawing instruction score (higher is better)
            tied_by_drawing = sorted(tied_indices, key=lambda i: drawing_scores[i], reverse=True)
            for new_rank, idx in enumerate(tied_by_drawing, start=1):
                candidates[idx]["rank"] = new_rank

            best_idx = tied_by_drawing[0]
            best_candidate = candidates[best_idx]
            best_candidate["cost"]["tiebreak_drawing_instruction_scoring"] = token_usage_for_tiebreak
        else:
            best_idx = scored_indices[0][0]
            best_candidate = candidates[best_idx]
    else:
        # the logic selection of the best candidate when critic_type == 'comparison'
        raise NotImplementedError("Currently only 'scoring' critic type is supported in best-of-N strategy.") # TODO: add support for 'comparison' critic type in best-of-N strategy.

    return best_candidate["gen_image_path"], best_candidate["edited_response"], candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate illustrative images and edit doctor responses using best-of-N strategy.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input JSON file containing conversations.")
    parser.add_argument("--output_dir", type=str, required=False, default=None, help="Path where the output JSON file and the generated images are be saved.")
    parser.add_argument("--backend_type", type=str, required=True,
                        choices=DOCTOR_BACKEND_CHOICES,
                        help="Type of backend to use for making drawing instructions for illustrative images and editing responses. Notice that the backend for generating images is fixed to gpt-image-1.5.")
    parser.add_argument("--critic_type", type=str, required=False, default="scoring", choices=["scoring", "comparison"], 
                        help="Type of critic to judge the quality of the generated image and response. If not specified, 'scoring' will be used as the default critic type.")
    parser.add_argument("--critic_backend_type", type=str, required=False,
                        choices=CRITIC_BACKEND_CHOICES, default=DEFAULT_CRITIC_BACKEND,
                        help="Type of backend to use for critiquing the quality of the generated image and response and making suggestions for improvement. If not specified, the default critic backend will be used.")
    parser.add_argument("--judge_backend_type", type=str, required=False,
                        choices=['gpt-5', 'gpt-5.1', 'gpt-5.2', 'gpt-5.4'], default=None,
                        help="Type of backend to use for judging the quality of the generated image and edited response. If not specified, no judgement will be made. Otherwise, judgement by scoring will be made using the given backend.")
    parser.add_argument("--use_input_doctor_response", action='store_true', help="Whether to use the input doctor response as the initial response. If not set, the initial text response will be regenerated instead of using the one from the input json file.")
    parser.add_argument("--num_candidates", type=int, required=False, default=5, help="The number of candidate images and edited responses to generate for each case.")
    args = parser.parse_args()

    backend_type = args.backend_type
    critic_backend_type = args.critic_backend_type
    critic_type = args.critic_type
    judge_backend_type = args.judge_backend_type
    flag_use_input_doctor_response = args.use_input_doctor_response
    num_candidates = args.num_candidates

    input_filepath = args.input_file
    output_folder = args.output_dir if args.output_dir is not None else os.path.join(os.path.dirname(input_filepath), f"output_bestOfN_{backend_type}_{critic_backend_type}_{critic_type}_{judge_backend_type}_{sanitize_filename(os.path.basename(input_filepath))}_{time.time()}")
    output_filename = os.path.basename(input_filepath)[:-len(".json")] + f"_{backend_type}_results"
    output_filepath = os.path.join(output_folder, output_filename + ".json")
    generated_image_save_dir = os.path.join(output_folder, f"gen_images")

    backend = backend_factory(backend_type)
    critic_backend = backend_factory(critic_backend_type)
    judge_backend = backend_factory(judge_backend_type) if judge_backend_type is not None else None

    if os.path.exists(generated_image_save_dir):
        shutil.rmtree(generated_image_save_dir)
    os.makedirs(generated_image_save_dir, exist_ok=True)

    with open(input_filepath, "r", encoding="utf-8") as f:
        json_data = json.load(f)
    
    with open(os.path.join(output_folder, "args.json"), "w", encoding="utf-8") as f:
        args_dict = vars(args)
        args_dict["_strategy"] = "bestOfN"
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

            generated_image_path, edited_response, candidates = make_illustrative_image_with_bestOfN(backend, gpt_image_backend, critic_backend, doctor_msg, patient_msg, report, generated_image_save_dir, num_candidates=num_candidates, critic_type=critic_type, judge_backend=judge_backend)
        except Exception as e:
            dprint(f"[red][ERROR][/red] Failed for case #{idx}: {e}")
            traceback.print_exc()
            edited_response = None
            generated_image_path = None
            if not flag_use_input_doctor_response: doctor_msg = None
            candidates = []

        entry["edited_doctor_response"] = edited_response
        entry["generated_illustrative_image_path"] = generated_image_path
        entry["candidates"] = candidates
        if not flag_use_input_doctor_response:
            entry["conversation"][1] = doctor_msg # update the conversation with the regenerated doctor response

        save_results_to_markdown(report, candidates, patient_msg, doctor_msg, save_path=os.path.join(output_folder, f"candidates_bestOfN_{idx}.md"), format='bestOfN')
        with open(os.path.join(output_folder, f"candidates_bestOfN_{idx}.json"), "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2)

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)