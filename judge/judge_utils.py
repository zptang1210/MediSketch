import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
from utils.debug_utils import dprint

def output_judgement(judge_results, filter=None, output_to_string=False, mode="scoring"):
    """Output the judge results.

    Args:
        judge_results: The judge results dict.
        filter: Optional list of criteria IDs to include.
        output_to_string: If True, return the string instead of printing.
        mode: "scoring" (default) or "comparison".
    """
    if judge_results is None:
        return None

    output_str = ''
    output_str += "[yellow]=== Judge Results ===[/yellow]\n"

    if filter is not None:
        criteria_to_output = [c for c in judge_results.get('criteria_evaluation', []) if c.get('criteria') in filter]
    else:
        criteria_to_output = judge_results.get('criteria_evaluation', [])

    if mode == "scoring":
        output_str += f"Total score: {judge_results.get('total_score', 'N/A')}\n"

        if criteria_to_output:
            output_str += f"[yellow]Criteria Evaluation {'with filter '+str(filter) if filter else ''}[/yellow]\n"
            for criterion in criteria_to_output:
                judgement = criterion.get('judgement', 'N/A')
                if judgement == "pass":
                    judgement_color = "green"
                elif judgement == "fail":
                    judgement_color = "red"
                else:
                    judgement_color = "yellow"
                points = criterion.get('points', 'N/A')
                output_str += f"  Criteria {criterion.get('criteria', 'N/A')} ([{judgement_color}]{judgement}[/{judgement_color}], points: {points}): {criterion.get('explanation', 'N/A')}\n"
                output_str += f"    Evidence: {criterion.get('evidence', 'N/A')}\n"

    elif mode == "comparison":
        overall_winner = judge_results.get('overall_winner', 'N/A')
        actual_winner = judge_results.get('actual_winner', 'N/A')
        winner_color = "green" if overall_winner == actual_winner else "red"
        output_str += f"Overall winner: [{winner_color}]{overall_winner}[/{winner_color}] (actual: {actual_winner})\n"
        overall_justification = judge_results.get('overall_winner_justification', 'N/A')
        output_str += f"Justification: {overall_justification}\n"

        if criteria_to_output:
            output_str += f"[yellow]Criteria Evaluation {'with filter '+str(filter) if filter else ''}[/yellow]\n"
            for criterion in criteria_to_output:
                cid = criterion.get('criteria', 'N/A')
                winner = criterion.get('winner', 'N/A')
                output_str += f"  Criteria {cid} (winner: [cyan]{winner}[/cyan])\n"

                for pair in ('A', 'B'):
                    judgement = criterion.get(f'judgement_for_pair_{pair}', 'N/A')
                    if judgement == "pass":
                        judgement_color = "green"
                    elif judgement == "fail":
                        judgement_color = "red"
                    else:
                        judgement_color = "yellow"
                    explanation = criterion.get(f'explanation_for_judgement_{pair}', 'N/A')
                    evidence = criterion.get(f'evidence_for_judgement_{pair}', 'N/A')
                    output_str += f"    Pair {pair}: ([{judgement_color}]{judgement}[/{judgement_color}]) {explanation}\n"
                    output_str += f"      Evidence: {evidence}\n"

                explanation_for_winner = criterion.get('explanation_for_winner', 'N/A')
                output_str += f"    Winner rationale: {explanation_for_winner}\n"

    output_str += "[yellow]=======================\n\n[/yellow]"
    if output_to_string:
        return output_str
    else:
        dprint(output_str)
        return None