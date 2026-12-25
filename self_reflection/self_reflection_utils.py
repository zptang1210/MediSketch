import os
import sys
import uuid
import shutil
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.debug_utils import dprint
from backends.backend_gpt import BackendGPT, set_openai_kwargs

openai_kwargs = set_openai_kwargs()
gpt_image_backend = BackendGPT(gpt_model='gpt-5-mini', openai_kwargs=openai_kwargs)

def save_image(image, save_dir, image_name=None):
    os.makedirs(save_dir, exist_ok=True)
    if image_name is not None:
        image_path = os.path.join(save_dir, image_name+'.png')
    else:
        unique_name = f"gpt_image_{uuid.uuid4().hex}.png"
        image_path = os.path.join(save_dir, unique_name)
    image.save(image_path)
    return image_path

def output_criticism(critic_results, filter=None, output_to_string=False):
    """Output the critic results."""
    if critic_results is None:
        return None
    
    output_str = ''
    output_str += "[yellow]=== Critique Results ===[/yellow]\n"
    output_str += f"Overall judgement: {critic_results.get('judgement', 'N/A')}\n"
    
    if filter is not None:
        criteria_to_output = [c for c in critic_results.get('criteria_evaluation', []) if c.get('criteria') in filter]
    else: 
        criteria_to_output = critic_results.get('criteria_evaluation', [])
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
            output_str += f"  Criteria {criterion.get('criteria', 'N/A')} ([{judgement_color}]{judgement}[/{judgement_color}]): {criterion.get('explanation', 'N/A')}\n"
            output_str += f"    Evidence: {criterion.get('evidence', 'N/A')}\n"
    
    if 'suggestions' in critic_results and critic_results['suggestions']:
        output_str += "[yellow]Suggestions:[/yellow]\n"
        for i, suggestion in enumerate(critic_results['suggestions'], 1):
            output_str += f"  {i}. {suggestion}\n"
    
    output_str += "[yellow]=======================\n\n[/yellow]"
    if output_to_string:
        return output_str
    else:
        dprint(output_str)
        return None

def save_results_to_markdown(report, info, patient_msg, doctor_msg, save_path, format='self_reflection'):
    if format == 'self_reflection':
        save_results_to_markdown_for_self_reflection(report, info, patient_msg, doctor_msg, save_path)
    elif format == 'bestOfN':
        save_results_to_markdown_for_bestOfN(report, info, patient_msg, doctor_msg, save_path)
    elif format == 'hybrid':
        save_results_to_markdown_for_hybrid_reflection(report, info, patient_msg, doctor_msg, save_path)
    else:
        raise ValueError(f"Unsupported format: {format}")

def save_results_to_markdown_for_self_reflection(report, logs, patient_msg, doctor_msg, save_path):
    history = logs.get("history") if isinstance(logs, dict) else logs
    best_attempt = logs.get("best_attempt") if isinstance(logs, dict) else None
    critique_passed = logs.get("critique_passed") if isinstance(logs, dict) else None

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    md_dir = os.path.dirname(save_path)
    assets_dir = os.path.join(md_dir, f"{Path(save_path).stem}_assets")
    os.makedirs(assets_dir, exist_ok=True)

    def _copy_to_assets(src_path, prefix):
        if not src_path or not os.path.exists(src_path):
            return None
        ext = Path(src_path).suffix if Path(src_path).suffix else ".png"
        dst_name = f"{prefix}_{uuid.uuid4().hex}{ext}"
        dst_path = os.path.join(assets_dir, dst_name)
        shutil.copy2(src_path, dst_path)
        return os.path.relpath(dst_path, md_dir)

    lines = []
    lines.append("# Self-Reflection Results\n")

    # Critique passed status
    if critique_passed is not None:
        if critique_passed:
            lines.append(
                f"<div style='padding:8px 12px;border-radius:8px;"
                f"border:1px solid #1a7f37;background:#dafbe1;color:#1a7f37;"
                f"font-weight:700;display:inline-block'>✅ Critique Passed (Best Attempt: #{best_attempt})</div>\n"
            )
        else:
            lines.append(
                f"<div style='padding:8px 12px;border-radius:8px;"
                f"border:1px solid #cf222e;background:#ffebe9;color:#cf222e;"
                f"font-weight:700;display:inline-block'>❌ Critique Did Not Pass (Best Attempt: #{best_attempt})</div>\n"
            )
    lines.append("")

    # Report section
    lines.append("## Medical Report\n")
    if isinstance(report, list):
        for i, item in enumerate(report):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text", "").strip()
                if text:
                    lines.append(f"{text}\n")
            elif item_type == "input_image":
                src = item.get("image_path")
                rel_img = _copy_to_assets(src, f"report_image_{i}")
                if rel_img is not None:
                    lines.append(f"![Report Image {i}]({rel_img})\n")
    else:
        lines.append(f"{str(report)}\n")

    # Original patient message and doctor response
    lines.append("## Original Patient Message and Doctor Response\n")
    lines.append(f"**Patient's Message:**\n{patient_msg}\n")
    lines.append(f"**Original Doctor Response:**\n{doctor_msg}\n")

    # Attempts section
    lines.append("## Self-Reflection Attempts\n")
    if not history:
        lines.append("_No attempts recorded._\n")
    else:
        for i, attempt in enumerate(history):
            attempt_id = attempt.get("attempt", i)
            action = attempt.get("action", "N/A")
            edited_response = attempt.get("edited_response")
            gen_image_path = attempt.get("gen_image_path")
            prev_image_path = attempt.get("prev_image_path")
            prev_response = attempt.get("prev_response")
            critic_results = attempt.get("critic_results")
            judge_results = attempt.get("judge_results")
            judge_type = attempt.get("judge_type")

            is_best = (best_attempt is not None and attempt_id == best_attempt)
            best_marker = " ⭐ **BEST ATTEMPT**" if is_best else ""
            lines.append(f"### Attempt {attempt_id}{best_marker}\n")
            lines.append(f"- **Action:** `{action}`\n")

            # Show prev image (edit_image or both)
            if action != "edit_response" and prev_image_path:
                rel_prev_img = _copy_to_assets(prev_image_path, f"attempt_{attempt_id}_prev")
                if rel_prev_img is not None:
                    lines.append(f"**Previous Illustrative Image**\n\n![Previous Image - Attempt {attempt_id}]({rel_prev_img})\n")

            # Show new generated image
            if gen_image_path:
                rel_gen_img = _copy_to_assets(gen_image_path, f"attempt_{attempt_id}_generated")
                if rel_gen_img is not None:
                    lines.append(f"**Generated Illustrative Image**\n\n![Generated Image - Attempt {attempt_id}]({rel_gen_img})\n")

            # Show prev response (edit_response or both)
            if action != "edit_image" and prev_response is not None:
                lines.append(f"**Previous Doctor Response:**\n{prev_response}\n")

            if edited_response is not None:
                lines.append("**Edited Doctor Response**\n")
                lines.append(f"{edited_response}\n")

            # Evaluation results rendering
            if critic_results or judge_results:
                lines.append("**Evaluation Results**\n")

                # Critic overall status badge
                if critic_results:
                    judgement = str(critic_results.get("judgement", "N/A")).lower()
                    status_style = {
                        "pass": ("✅ PASS", "#1a7f37", "#dafbe1"),
                        "edit_response": ("📝 EDIT RESPONSE", "#9a6700", "#fff8c5"),
                        "edit_image": ("🖼️ EDIT IMAGE", "#8250df", "#fbefff"),
                        "fail": ("❌ FAIL", "#cf222e", "#ffebe9"),
                    }
                    status_label, fg, bg = status_style.get(
                        judgement, ("ℹ️ UNKNOWN", "#57606a", "#f6f8fa")
                    )
                    critic_total_score = critic_results.get("total_score")
                    score_suffix = f" | Score: {critic_total_score}" if critic_total_score is not None else ""
                    lines.append(
                        f"<div style='padding:8px 12px;border-radius:8px;"
                        f"border:1px solid {fg};background:{bg};color:{fg};"
                        f"font-weight:700;display:inline-block'>Critic: {status_label}{score_suffix}</div>"
                        f"&nbsp;&nbsp;"
                    )

                if judge_type == "scoring" and judge_results:
                    # Scoring: badge + interleaved critic/judge table
                    total_score = judge_results.get("total_score", "N/A")
                    lines.append(
                        f"<div style='padding:8px 12px;border-radius:8px;"
                        f"border:1px solid #0969da;background:#ddf4ff;color:#0969da;"
                        f"font-weight:700;display:inline-block'>Judge Score: {total_score}</div>\n"
                    )

                    judge_by_id = {}
                    for jc in (judge_results.get("criteria_evaluation") or []):
                        judge_by_id[str(jc.get("criteria", ""))] = jc

                    critic_criteria = (critic_results.get("criteria_evaluation") or []) if critic_results else []
                    if critic_criteria or judge_by_id:
                        lines.append("\n| Criteria | Source | Judgement | Points | Explanation | Evidence |")
                        lines.append("|---|---|---|---|---|---|")
                        for c in critic_criteria:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            critic_icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            critic_expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            critic_evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()

                            jc = judge_by_id.get(cid, {})
                            j_judgement = str(jc.get("judgement", "N/A")).lower() if jc else "N/A"
                            judge_icon = "✅" if j_judgement == "pass" else ("❌" if j_judgement == "fail" else "⚪")
                            points = jc.get("points", "N/A") if jc else "N/A"
                            judge_expl = str(jc.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip() if jc else ""
                            judge_evidence = str(jc.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip() if jc else ""

                            lines.append(
                                f"| `{cid}` | **Critic** "
                                f"| {critic_icon} **{c_judgement.upper()}** | — "
                                f"| {critic_expl} | {critic_evidence} |"
                            )
                            lines.append(
                                f"| `{cid}` | **Judge** "
                                f"| {judge_icon} **{j_judgement.upper()}** | {points} "
                                f"| {judge_expl} | {judge_evidence} |"
                            )
                        lines.append("")

                else:
                    # None or comparison: critic-only table
                    lines.append("\n")
                    critic_criteria = (critic_results.get("criteria_evaluation") or []) if critic_results else []
                    if critic_criteria:
                        lines.append("| Criteria | Judgement | Explanation | Evidence |")
                        lines.append("|---|---|---|---|")
                        for c in critic_criteria:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            critic_icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            critic_expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            critic_evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()
                            lines.append(
                                f"| `{cid}` | {critic_icon} **{c_judgement.upper()}** "
                                f"| {critic_expl} | {critic_evidence} |"
                            )
                        lines.append("")

                    # Comparison: separate judge table
                    if judge_type == "comparison" and judge_results:
                        overall_winner = judge_results.get("overall_winner", "N/A")
                        actual_winner = judge_results.get("actual_winner", "N/A")
                        correct = overall_winner == actual_winner
                        winner_color = "#1a7f37" if correct else "#cf222e"
                        winner_bg = "#dafbe1" if correct else "#ffebe9"
                        lines.append(
                            f"<div style='padding:8px 12px;border-radius:8px;"
                            f"border:1px solid {winner_color};background:{winner_bg};color:{winner_color};"
                            f"font-weight:700;display:inline-block'>"
                            f"Judge Winner: {overall_winner} (actual: {actual_winner})</div>\n"
                        )
                        overall_justification = judge_results.get("overall_winner_justification", "")
                        if overall_justification:
                            lines.append(f"> {overall_justification.replace(chr(10), ' ')}\n")

                        judge_criteria = judge_results.get("criteria_evaluation") or []
                        if judge_criteria:
                            lines.append("| Criteria | Winner | Pair A | Explanation A | Evidence A | Pair B | Explanation B | Evidence B | Winner Rationale |")
                            lines.append("|---|---|---|---|---|---|---|---|---|")
                            for jc in judge_criteria:
                                cid = str(jc.get("criteria", "N/A"))
                                winner = jc.get("winner", "N/A")
                                j_a = str(jc.get("judgement_for_pair_A", "N/A")).lower()
                                j_b = str(jc.get("judgement_for_pair_B", "N/A")).lower()
                                icon_a = "✅" if j_a == "pass" else ("❌" if j_a == "fail" else "⚪")
                                icon_b = "✅" if j_b == "pass" else ("❌" if j_b == "fail" else "⚪")
                                expl_a = str(jc.get("explanation_for_judgement_A", "")).replace("\n", " ").replace("|", "\\|").strip()
                                evid_a = str(jc.get("evidence_for_judgement_A", "")).replace("\n", " ").replace("|", "\\|").strip()
                                expl_b = str(jc.get("explanation_for_judgement_B", "")).replace("\n", " ").replace("|", "\\|").strip()
                                evid_b = str(jc.get("evidence_for_judgement_B", "")).replace("\n", " ").replace("|", "\\|").strip()
                                rationale = str(jc.get("explanation_for_winner", "")).replace("\n", " ").replace("|", "\\|").strip()
                                lines.append(
                                    f"| `{cid}` | **{winner}** "
                                    f"| {icon_a} **{j_a.upper()}** | {expl_a} | {evid_a} "
                                    f"| {icon_b} **{j_b.upper()}** | {expl_b} | {evid_b} "
                                    f"| {rationale} |"
                                )
                            lines.append("")

                suggestions = (critic_results.get("suggestions") or []) if critic_results else []
                if suggestions:
                    lines.append("**Actionable Suggestions**\n")
                    for s_idx, suggestion in enumerate(suggestions, 1):
                        lines.append(f"{s_idx}. {suggestion}")
                    lines.append("")

            # Cost (inline)
            cost = attempt.get("cost", {})
            if cost:
                edition_cost = cost.get("edition", {})
                criticism_cost = cost.get("criticism", {})
                lines.append("**Cost**\n")
                lines.append(f"- **Edition** — prompt tokens: {edition_cost.get('prompt_tokens', 0)}, "
                             f"completion tokens: {edition_cost.get('completion_tokens', 0)}, "
                             f"images edited: {edition_cost.get('num_image_edited', 0)}")
                lines.append(f"- **Criticism** — prompt tokens: {criticism_cost.get('prompt_tokens', 0)}, "
                             f"completion tokens: {criticism_cost.get('completion_tokens', 0)}\n")

        # Cost summary table
        lines.append("---\n")
        lines.append("## Cost & Performance Summary\n")

        # Show critique_passed status
        if critique_passed is not None:
            if critique_passed:
                lines.append(
                    f"<div style='padding:8px 12px;border-radius:8px;"
                    f"border:1px solid #1a7f37;background:#dafbe1;color:#1a7f37;"
                    f"font-weight:700;display:inline-block'>✅ Critique Passed (Best Attempt: #{best_attempt})</div>\n"
                )
            else:
                lines.append(
                    f"<div style='padding:8px 12px;border-radius:8px;"
                    f"border:1px solid #cf222e;background:#ffebe9;color:#cf222e;"
                    f"font-weight:700;display:inline-block'>❌ Critique Did Not Pass (Best Attempt: #{best_attempt})</div>\n"
                )
        lines.append("")

        has_judge = any(attempt.get("judge_results") for attempt in history)
        header = "| Attempt | Action | Critic Score |"
        sep = "|---|---|---|"
        if has_judge:
            header += " Judge Score |"
            sep += "---|"
        header += " Edition Tokens (P+C) | Criticism Tokens (P+C) | Total Tokens |"
        sep += "---|---|---|"
        lines.append(header)
        lines.append(sep)
        grand_ed_p = grand_ed_c = grand_cr_p = grand_cr_c = 0
        for i, attempt in enumerate(history):
            attempt_id = attempt.get("attempt", i)
            action = attempt.get("action", "N/A")
            critic_results_row = attempt.get("critic_results")
            judge_results = attempt.get("judge_results")
            judge_type = attempt.get("judge_type")
            cost = attempt.get("cost", {})
            edition_cost = cost.get("edition", {}) if cost else {}
            criticism_cost = cost.get("criticism", {}) if cost else {}

            ed_p = edition_cost.get("prompt_tokens", 0)
            ed_c = edition_cost.get("completion_tokens", 0)
            cr_p = criticism_cost.get("prompt_tokens", 0)
            cr_c = criticism_cost.get("completion_tokens", 0)
            total = ed_p + ed_c + cr_p + cr_c
            grand_ed_p += ed_p
            grand_ed_c += ed_c
            grand_cr_p += cr_p
            grand_cr_c += cr_c

            is_best_row = (best_attempt is not None and attempt_id == best_attempt)
            attempt_cell = f"**{attempt_id} ⭐**" if is_best_row else str(attempt_id)
            critic_score_cell = critic_results_row.get("total_score", "—") if critic_results_row else "—"
            row = f"| {attempt_cell} | `{action}` | {critic_score_cell} |"
            if has_judge:
                if judge_results and judge_type == "scoring":
                    judge_score = judge_results.get("total_score", "—")
                elif judge_results and judge_type == "comparison":
                    judge_score = judge_results.get("overall_winner", "—")
                else:
                    judge_score = "—"
                row += f" {judge_score} |"
            row += f" {ed_p}+{ed_c} | {cr_p}+{cr_c} | {total} |"
            lines.append(row)

        grand_edition = grand_ed_p + grand_ed_c
        grand_criticism = grand_cr_p + grand_cr_c
        grand_total = grand_edition + grand_criticism
        totals_row = f"| **Total** | — | — |"
        if has_judge:
            totals_row += " — |"
        totals_row += f" **{grand_ed_p}+{grand_ed_c}** ({grand_edition}) | **{grand_cr_p}+{grand_cr_c}** ({grand_criticism}) | **{grand_total}** |"
        lines.append(totals_row)
        lines.append("")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_results_to_markdown_for_hybrid_reflection(report, logs, patient_msg, doctor_msg, save_path):
    history = logs.get("history") if isinstance(logs, dict) else logs
    best_attempt = logs.get("best_attempt") if isinstance(logs, dict) else None
    critique_passed = logs.get("critique_passed") if isinstance(logs, dict) else None

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    md_dir = os.path.dirname(save_path)
    assets_dir = os.path.join(md_dir, f"{Path(save_path).stem}_assets")
    os.makedirs(assets_dir, exist_ok=True)

    def _copy_to_assets(src_path, prefix):
        if not src_path or not os.path.exists(src_path):
            return None
        ext = Path(src_path).suffix if Path(src_path).suffix else ".png"
        dst_name = f"{prefix}_{uuid.uuid4().hex}{ext}"
        dst_path = os.path.join(assets_dir, dst_name)
        shutil.copy2(src_path, dst_path)
        return os.path.relpath(dst_path, md_dir)

    lines = []
    lines.append("# Hybrid Reflection Results\n")

    # Critique passed status
    if critique_passed is not None:
        if critique_passed:
            lines.append(
                f"<div style='padding:8px 12px;border-radius:8px;"
                f"border:1px solid #1a7f37;background:#dafbe1;color:#1a7f37;"
                f"font-weight:700;display:inline-block'>✅ Critique Passed (Best Attempt: #{best_attempt})</div>\n"
            )
        else:
            lines.append(
                f"<div style='padding:8px 12px;border-radius:8px;"
                f"border:1px solid #cf222e;background:#ffebe9;color:#cf222e;"
                f"font-weight:700;display:inline-block'>❌ Critique Did Not Pass (Best Attempt: #{best_attempt})</div>\n"
            )
    lines.append("")

    # Report section
    lines.append("## Medical Report\n")
    if isinstance(report, list):
        for i, item in enumerate(report):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text", "").strip()
                if text:
                    lines.append(f"{text}\n")
            elif item_type == "input_image":
                src = item.get("image_path")
                rel_img = _copy_to_assets(src, f"report_image_{i}")
                if rel_img is not None:
                    lines.append(f"![Report Image {i}]({rel_img})\n")
    else:
        lines.append(f"{str(report)}\n")

    # Original patient message and doctor response
    lines.append("## Original Patient Message and Doctor Response\n")
    lines.append(f"**Patient's Message:**\n{patient_msg}\n")
    lines.append(f"**Original Doctor Response:**\n{doctor_msg}\n")

    # Attempts section
    lines.append("## Hybrid Reflection Attempts\n")
    if not history:
        lines.append("_No attempts recorded._\n")
    else:
        for i, attempt in enumerate(history):
            attempt_id = attempt.get("attempt", i)
            action = attempt.get("action", "N/A")
            gen_image_path = attempt.get("gen_image_path")
            prev_image_path = attempt.get("prev_image_path")
            prev_response = attempt.get("prev_response")
            edited_response = attempt.get("edited_response")
            critic_results = attempt.get("critic_results")
            judge_results = attempt.get("judge_results")
            judge_type = attempt.get("judge_type")
            candidates = attempt.get("candidates", [])

            is_best = (best_attempt is not None and attempt_id == best_attempt)
            best_marker = " ⭐ **BEST ATTEMPT**" if is_best else ""
            lines.append(f"### Attempt {attempt_id}{best_marker}\n")
            lines.append(f"- **Action:** `{action}`\n")

            # Show prev image (for edit_image / initial_generation after reset)
            if action != "edit_response" and prev_image_path:
                rel_prev_img = _copy_to_assets(prev_image_path, f"attempt_{attempt_id}_prev")
                if rel_prev_img is not None:
                    lines.append(f"**Previous Illustrative Image**\n\n![Previous Image - Attempt {attempt_id}]({rel_prev_img})\n")

            # Show prev response (for edit_response)
            if action != "edit_image" and prev_response is not None:
                lines.append(f"**Previous Doctor Response:**\n{prev_response}\n")

            # Candidates subsection (best-of-N selection)
            if candidates:
                num_candidates = len(candidates)
                lines.append(f"#### Candidates (Best-of-{num_candidates} Selection)\n")
                lines.append("| Candidate | Score | Selected |")
                lines.append("|---|---|---|")
                for c in candidates:
                    cid = c.get("id", "?")
                    c_cr = c.get("critic_results") or {}
                    score = c_cr.get("total_score", "—")
                    is_selected = c.get("is_best", False)
                    selected_mark = "✅ **Best**" if is_selected else ""
                    lines.append(f"| #{cid} | {score} | {selected_mark} |")
                lines.append("")

                for c in candidates:
                    cid = c.get("id", "?")
                    c_img = c.get("gen_image_path")
                    c_resp = c.get("edited_response")
                    c_cr = c.get("critic_results") or {}
                    is_selected = c.get("is_best", False)

                    badge = " ✅ **Selected**" if is_selected else ""
                    lines.append(f"<details><summary>Candidate #{cid}{badge} — Score: {c_cr.get('total_score', '—')}</summary>\n")

                    if c_img:
                        rel_c_img = _copy_to_assets(c_img, f"attempt_{attempt_id}_candidate_{cid}")
                        if rel_c_img is not None:
                            lines.append(f"\n![Candidate {cid} Image]({rel_c_img})\n")

                    if c_resp is not None:
                        lines.append(f"\n**Response:**\n{c_resp}\n")

                    criteria_list = c_cr.get("criteria_evaluation") or []
                    if criteria_list:
                        lines.append("\n| Criteria | Judgement | Points | Explanation | Evidence |")
                        lines.append("|---|---|---|---|---|")
                        for c_item in criteria_list:
                            crit_id = str(c_item.get("criteria", "N/A"))
                            c_judgement = str(c_item.get("judgement", "N/A")).lower()
                            icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            points = c_item.get("points", "N/A")
                            expl = str(c_item.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            evidence = str(c_item.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()
                            lines.append(f"| `{crit_id}` | {icon} **{c_judgement.upper()}** | {points} | {expl} | {evidence} |")
                        lines.append("")

                    lines.append("</details>\n")

            # Selected best candidate's image and response
            if gen_image_path:
                rel_gen_img = _copy_to_assets(gen_image_path, f"attempt_{attempt_id}_generated")
                if rel_gen_img is not None:
                    lines.append(f"**Generated Illustrative Image (Selected)**\n\n![Generated Image - Attempt {attempt_id}]({rel_gen_img})\n")

            if edited_response is not None:
                lines.append("**Edited Doctor Response**\n")
                lines.append(f"{edited_response}\n")

            # Evaluation results (final critic + optional judge for the selected candidate)
            if critic_results or judge_results:
                lines.append("**Evaluation Results**\n")

                # Critic overall status badge
                if critic_results:
                    judgement = str(critic_results.get("judgement", "N/A")).lower()
                    status_style = {
                        "pass": ("✅ PASS", "#1a7f37", "#dafbe1"),
                        "edit_response": ("📝 EDIT RESPONSE", "#9a6700", "#fff8c5"),
                        "edit_image": ("🖼️ EDIT IMAGE", "#8250df", "#fbefff"),
                        "fail": ("❌ FAIL", "#cf222e", "#ffebe9"),
                    }
                    status_label, fg, bg = status_style.get(
                        judgement, ("ℹ️ UNKNOWN", "#57606a", "#f6f8fa")
                    )
                    critic_total_score = critic_results.get("total_score")
                    score_suffix = f" | Score: {critic_total_score}" if critic_total_score is not None else ""
                    lines.append(
                        f"<div style='padding:8px 12px;border-radius:8px;"
                        f"border:1px solid {fg};background:{bg};color:{fg};"
                        f"font-weight:700;display:inline-block'>Critic: {status_label}{score_suffix}</div>"
                        f"&nbsp;&nbsp;"
                    )

                if judge_type == "scoring" and judge_results:
                    total_score = judge_results.get("total_score", "N/A")
                    lines.append(
                        f"<div style='padding:8px 12px;border-radius:8px;"
                        f"border:1px solid #0969da;background:#ddf4ff;color:#0969da;"
                        f"font-weight:700;display:inline-block'>Judge Score: {total_score}</div>\n"
                    )

                    judge_by_id = {}
                    for jc in (judge_results.get("criteria_evaluation") or []):
                        judge_by_id[str(jc.get("criteria", ""))] = jc

                    critic_criteria = (critic_results.get("criteria_evaluation") or []) if critic_results else []
                    if critic_criteria or judge_by_id:
                        lines.append("\n| Criteria | Source | Judgement | Points | Explanation | Evidence |")
                        lines.append("|---|---|---|---|---|---|")
                        for c in critic_criteria:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            critic_icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            critic_expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            critic_evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()

                            jc = judge_by_id.get(cid, {})
                            j_judgement = str(jc.get("judgement", "N/A")).lower() if jc else "N/A"
                            judge_icon = "✅" if j_judgement == "pass" else ("❌" if j_judgement == "fail" else "⚪")
                            points = jc.get("points", "N/A") if jc else "N/A"
                            judge_expl = str(jc.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip() if jc else ""
                            judge_evidence = str(jc.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip() if jc else ""

                            lines.append(
                                f"| `{cid}` | **Critic** "
                                f"| {critic_icon} **{c_judgement.upper()}** | — "
                                f"| {critic_expl} | {critic_evidence} |"
                            )
                            lines.append(
                                f"| `{cid}` | **Judge** "
                                f"| {judge_icon} **{j_judgement.upper()}** | {points} "
                                f"| {judge_expl} | {judge_evidence} |"
                            )
                        lines.append("")

                else:
                    lines.append("\n")
                    critic_criteria = (critic_results.get("criteria_evaluation") or []) if critic_results else []
                    if critic_criteria:
                        lines.append("| Criteria | Judgement | Explanation | Evidence |")
                        lines.append("|---|---|---|---|")
                        for c in critic_criteria:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            critic_icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            critic_expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            critic_evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()
                            lines.append(
                                f"| `{cid}` | {critic_icon} **{c_judgement.upper()}** "
                                f"| {critic_expl} | {critic_evidence} |"
                            )
                        lines.append("")

                    if judge_type == "comparison" and judge_results:
                        overall_winner = judge_results.get("overall_winner", "N/A")
                        actual_winner = judge_results.get("actual_winner", "N/A")
                        correct = overall_winner == actual_winner
                        winner_color = "#1a7f37" if correct else "#cf222e"
                        winner_bg = "#dafbe1" if correct else "#ffebe9"
                        lines.append(
                            f"<div style='padding:8px 12px;border-radius:8px;"
                            f"border:1px solid {winner_color};background:{winner_bg};color:{winner_color};"
                            f"font-weight:700;display:inline-block'>"
                            f"Judge Winner: {overall_winner} (actual: {actual_winner})</div>\n"
                        )
                        overall_justification = judge_results.get("overall_winner_justification", "")
                        if overall_justification:
                            lines.append(f"> {overall_justification.replace(chr(10), ' ')}\n")

                        judge_criteria = judge_results.get("criteria_evaluation") or []
                        if judge_criteria:
                            lines.append("| Criteria | Winner | Pair A | Explanation A | Evidence A | Pair B | Explanation B | Evidence B | Winner Rationale |")
                            lines.append("|---|---|---|---|---|---|---|---|---|")
                            for jc in judge_criteria:
                                cid = str(jc.get("criteria", "N/A"))
                                winner = jc.get("winner", "N/A")
                                j_a = str(jc.get("judgement_for_pair_A", "N/A")).lower()
                                j_b = str(jc.get("judgement_for_pair_B", "N/A")).lower()
                                icon_a = "✅" if j_a == "pass" else ("❌" if j_a == "fail" else "⚪")
                                icon_b = "✅" if j_b == "pass" else ("❌" if j_b == "fail" else "⚪")
                                expl_a = str(jc.get("explanation_for_judgement_A", "")).replace("\n", " ").replace("|", "\\|").strip()
                                evid_a = str(jc.get("evidence_for_judgement_A", "")).replace("\n", " ").replace("|", "\\|").strip()
                                expl_b = str(jc.get("explanation_for_judgement_B", "")).replace("\n", " ").replace("|", "\\|").strip()
                                evid_b = str(jc.get("evidence_for_judgement_B", "")).replace("\n", " ").replace("|", "\\|").strip()
                                rationale = str(jc.get("explanation_for_winner", "")).replace("\n", " ").replace("|", "\\|").strip()
                                lines.append(
                                    f"| `{cid}` | **{winner}** "
                                    f"| {icon_a} **{j_a.upper()}** | {expl_a} | {evid_a} "
                                    f"| {icon_b} **{j_b.upper()}** | {expl_b} | {evid_b} "
                                    f"| {rationale} |"
                                )
                            lines.append("")

                suggestions = (critic_results.get("suggestions") or []) if critic_results else []
                if suggestions:
                    lines.append("**Actionable Suggestions**\n")
                    for s_idx, suggestion in enumerate(suggestions, 1):
                        lines.append(f"{s_idx}. {suggestion}")
                    lines.append("")

            # Cost
            cost = attempt.get("cost", {})
            if cost:
                edition_cost = cost.get("edition", {})
                criticism_cost = cost.get("criticism", {})
                lines.append("**Cost**\n")
                lines.append(f"- **Edition** — prompt tokens: {edition_cost.get('prompt_tokens', 0)}, "
                             f"completion tokens: {edition_cost.get('completion_tokens', 0)}, "
                             f"images edited: {edition_cost.get('num_image_edited', 0)}")
                lines.append(f"- **Criticism** — prompt tokens: {criticism_cost.get('prompt_tokens', 0)}, "
                             f"completion tokens: {criticism_cost.get('completion_tokens', 0)}\n")

        # Cost summary table
        lines.append("---\n")
        lines.append("## Cost & Performance Summary\n")

        # Show critique_passed status
        if critique_passed is not None:
            if critique_passed:
                lines.append(
                    f"<div style='padding:8px 12px;border-radius:8px;"
                    f"border:1px solid #1a7f37;background:#dafbe1;color:#1a7f37;"
                    f"font-weight:700;display:inline-block'>✅ Critique Passed (Best Attempt: #{best_attempt})</div>\n"
                )
            else:
                lines.append(
                    f"<div style='padding:8px 12px;border-radius:8px;"
                    f"border:1px solid #cf222e;background:#ffebe9;color:#cf222e;"
                    f"font-weight:700;display:inline-block'>❌ Critique Did Not Pass (Best Attempt: #{best_attempt})</div>\n"
                )
        lines.append("")

        has_judge = any(attempt.get("judge_results") for attempt in history)
        header = "| Attempt | Action | Candidates | Critic Score |"
        sep = "|---|---|---|---|"
        if has_judge:
            header += " Judge Score |"
            sep += "---|"
        header += " Edition Tokens (P+C) | Criticism Tokens (P+C) | Total Tokens |"
        sep += "---|---|---|"
        lines.append(header)
        lines.append(sep)
        grand_ed_p = grand_ed_c = grand_cr_p = grand_cr_c = 0
        for i, attempt in enumerate(history):
            attempt_id = attempt.get("attempt", i)
            action = attempt.get("action", "N/A")
            candidates = attempt.get("candidates", [])
            num_candidates = len(candidates)
            critic_results_row = attempt.get("critic_results")
            judge_results = attempt.get("judge_results")
            judge_type = attempt.get("judge_type")
            cost = attempt.get("cost", {})
            edition_cost = cost.get("edition", {}) if cost else {}
            criticism_cost = cost.get("criticism", {}) if cost else {}

            ed_p = edition_cost.get("prompt_tokens", 0)
            ed_c = edition_cost.get("completion_tokens", 0)
            cr_p = criticism_cost.get("prompt_tokens", 0)
            cr_c = criticism_cost.get("completion_tokens", 0)
            total = ed_p + ed_c + cr_p + cr_c
            grand_ed_p += ed_p
            grand_ed_c += ed_c
            grand_cr_p += cr_p
            grand_cr_c += cr_c

            is_best_row = (best_attempt is not None and attempt_id == best_attempt)
            attempt_cell = f"**{attempt_id} ⭐**" if is_best_row else str(attempt_id)
            critic_score_cell = critic_results_row.get("total_score", "—") if critic_results_row else "—"
            row = f"| {attempt_cell} | `{action}` | {num_candidates} | {critic_score_cell} |"
            if has_judge:
                if judge_results and judge_type == "scoring":
                    judge_score = judge_results.get("total_score", "—")
                elif judge_results and judge_type == "comparison":
                    judge_score = judge_results.get("overall_winner", "—")
                else:
                    judge_score = "—"
                row += f" {judge_score} |"
            row += f" {ed_p}+{ed_c} | {cr_p}+{cr_c} | {total} |"
            lines.append(row)

        grand_edition = grand_ed_p + grand_ed_c
        grand_criticism = grand_cr_p + grand_cr_c
        grand_total = grand_edition + grand_criticism
        totals_row = f"| **Total** | — | — | — |"
        if has_judge:
            totals_row += " — |"
        totals_row += f" **{grand_ed_p}+{grand_ed_c}** ({grand_edition}) | **{grand_cr_p}+{grand_cr_c}** ({grand_criticism}) | **{grand_total}** |"
        lines.append(totals_row)
        lines.append("")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def save_results_to_markdown_for_bestOfN(report, candidates, patient_msg, doctor_msg, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    md_dir = os.path.dirname(save_path)
    assets_dir = os.path.join(md_dir, f"{Path(save_path).stem}_assets")
    os.makedirs(assets_dir, exist_ok=True)

    def _copy_to_assets(src_path, prefix):
        if not src_path or not os.path.exists(src_path):
            return None
        ext = Path(src_path).suffix if Path(src_path).suffix else ".png"
        dst_name = f"{prefix}_{uuid.uuid4().hex}{ext}"
        dst_path = os.path.join(assets_dir, dst_name)
        shutil.copy2(src_path, dst_path)
        return os.path.relpath(dst_path, md_dir)

    lines = []
    lines.append("# Best-of-N Results\n")

    # Report section
    lines.append("## Medical Report\n")
    if isinstance(report, list):
        for i, item in enumerate(report):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text", "").strip()
                if text:
                    lines.append(f"{text}\n")
            elif item_type == "input_image":
                src = item.get("image_path")
                rel_img = _copy_to_assets(src, f"report_image_{i}")
                if rel_img is not None:
                    lines.append(f"![Report Image {i}]({rel_img})\n")
    else:
        lines.append(f"{str(report)}\n")

    # Original patient message and doctor response
    lines.append("## Original Patient Message and Doctor Response\n")
    lines.append(f"**Patient's Message:**\n{patient_msg}\n")
    lines.append(f"**Original Doctor Response:**\n{doctor_msg}\n")

    # Sort candidates: rank=1 first, then ascending rank, then unranked (rank=None) last
    def _sort_key(cand):
        r = cand.get("rank")
        return (1, r) if r is not None else (2, float("inf"))

    sorted_candidates = sorted(candidates, key=_sort_key)

    lines.append("## Candidates\n")
    if not sorted_candidates:
        lines.append("_No candidates recorded._\n")
    else:
        for candidate in sorted_candidates:
            cand_id = candidate.get("id")
            rank = candidate.get("rank")
            is_best = rank == 1
            gen_image_path = candidate.get("gen_image_path")
            edited_response = candidate.get("edited_response")
            drawing_instruction = candidate.get("drawing_instruction")
            drawing_instruction_judge_results = candidate.get("drawing_instruction_judge_results")
            critic_results = candidate.get("critic_results")
            judge_results = candidate.get("judge_results")
            cost = candidate.get("cost", {})

            id_label = f"#{cand_id}" if cand_id is not None else "?"

            # Section header — highlight the best candidate
            if is_best:
                lines.append(f"### 🏆 Candidate {id_label} — **BEST (Rank 1)**\n")
                lines.append(
                    "<div style='padding:10px 14px;border-radius:8px;"
                    "border:2px solid #1a7f37;background:#dafbe1;color:#1a7f37;"
                    "font-weight:700;font-size:1.1em;display:inline-block'>"
                    "✅ Best Candidate (Rank 1)</div>\n"
                )
            else:
                rank_label = f"Rank {rank}" if rank is not None else "Unranked"
                lines.append(f"### Candidate {id_label} — {rank_label}\n")

            # Generated image
            if gen_image_path:
                rel_gen_img = _copy_to_assets(gen_image_path, f"candidate_{cand_id}_generated")
                if rel_gen_img is not None:
                    lines.append(f"**Generated Illustrative Image**\n\n![Generated Image - Candidate {id_label}]({rel_gen_img})\n")

            # Edited response
            if edited_response is not None:
                lines.append("**Edited Doctor Response**\n")
                lines.append(f"{edited_response}\n")

            # Drawing instruction (folded by default)
            if drawing_instruction is not None:
                lines.append("<details>")
                lines.append("<summary><b>Drawing Instruction</b></summary>\n")
                lines.append(f"{drawing_instruction}\n")
                lines.append("</details>\n")

            # Drawing instruction judge results (folded; present only for tie-broken candidates)
            if drawing_instruction_judge_results is not None:
                di_total = drawing_instruction_judge_results.get("total_score", "N/A")
                lines.append("<details>")
                lines.append(f"<summary><b>Drawing Instruction Score: {di_total}</b></summary>\n")
                di_criteria = drawing_instruction_judge_results.get("criteria_evaluation") or []
                if di_criteria:
                    lines.append("| Criteria | Judgement | Points | Explanation | Evidence |")
                    lines.append("|---|---|---|---|---|")
                    for c in di_criteria:
                        cid = str(c.get("criteria", "N/A"))
                        c_judgement = str(c.get("judgement", "N/A")).lower()
                        icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                        points = c.get("points", "N/A")
                        expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                        evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()
                        lines.append(f"| `{cid}` | {icon} **{c_judgement.upper()}** | {points} | {expl} | {evidence} |")
                    lines.append("")
                lines.append("</details>\n")

            # Evaluation results
            if critic_results or judge_results:
                lines.append("**Evaluation Results**\n")

                # Score badges
                score_color = "#1a7f37" if is_best else "#0969da"
                score_bg = "#dafbe1" if is_best else "#ddf4ff"
                if critic_results:
                    critic_score = critic_results.get("total_score", "N/A")
                    lines.append(
                        f"<div style='padding:8px 12px;border-radius:8px;"
                        f"border:1px solid {score_color};background:{score_bg};color:{score_color};"
                        f"font-weight:700;display:inline-block'>Critic Score: {critic_score}</div>"
                        f"&nbsp;&nbsp;"
                    )
                if judge_results:
                    judge_score = judge_results.get("total_score", "N/A")
                    lines.append(
                        f"<div style='padding:8px 12px;border-radius:8px;"
                        f"border:1px solid #0969da;background:#ddf4ff;color:#0969da;"
                        f"font-weight:700;display:inline-block'>Judge Score: {judge_score}</div>\n"
                    )
                else:
                    lines.append("\n")

                if critic_results and judge_results:
                    # Interleaved table: one row per criteria for critic, then judge
                    judge_by_id = {
                        str(jc.get("criteria", "")): jc
                        for jc in (judge_results.get("criteria_evaluation") or [])
                    }
                    critic_criteria = critic_results.get("criteria_evaluation") or []
                    if critic_criteria or judge_by_id:
                        lines.append("| Criteria | Source | Judgement | Points | Explanation | Evidence |")
                        lines.append("|---|---|---|---|---|---|")
                        for c in critic_criteria:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            critic_icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            critic_points = c.get("points", "N/A")
                            critic_expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            critic_evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()

                            jc = judge_by_id.get(cid, {})
                            j_judgement = str(jc.get("judgement", "N/A")).lower() if jc else "N/A"
                            judge_icon = "✅" if j_judgement == "pass" else ("❌" if j_judgement == "fail" else "⚪")
                            judge_points = jc.get("points", "N/A") if jc else "N/A"
                            judge_expl = str(jc.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip() if jc else ""
                            judge_evidence = str(jc.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip() if jc else ""

                            lines.append(
                                f"| `{cid}` | **Critic** "
                                f"| {critic_icon} **{c_judgement.upper()}** | {critic_points} "
                                f"| {critic_expl} | {critic_evidence} |"
                            )
                            lines.append(
                                f"| `{cid}` | **Judge** "
                                f"| {judge_icon} **{j_judgement.upper()}** | {judge_points} "
                                f"| {judge_expl} | {judge_evidence} |"
                            )
                        lines.append("")
                else:
                    # Single-source table
                    scoring_results = critic_results if critic_results else judge_results
                    criteria_list = scoring_results.get("criteria_evaluation") or []
                    if criteria_list:
                        lines.append("| Criteria | Judgement | Points | Explanation | Evidence |")
                        lines.append("|---|---|---|---|---|")
                        for c in criteria_list:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            points = c.get("points", "N/A")
                            expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()
                            lines.append(
                                f"| `{cid}` | {icon} **{c_judgement.upper()}** | {points} "
                                f"| {expl} | {evidence} |"
                            )
                        lines.append("")

                # Suggestions (critic first, then judge)
                for res in [r for r in [critic_results, judge_results] if r]:
                    suggestions = res.get("suggestions") or []
                    if suggestions:
                        lines.append("**Actionable Suggestions**\n")
                        for s_idx, suggestion in enumerate(suggestions, 1):
                            lines.append(f"{s_idx}. {suggestion}")
                        lines.append("")

            # Cost
            if cost:
                edition_cost = cost.get("edition", {})
                criticism_cost = cost.get("criticism", {})
                lines.append("**Cost**\n")
                lines.append(f"- **Edition** — prompt tokens: {edition_cost.get('prompt_tokens', 0)}, "
                             f"completion tokens: {edition_cost.get('completion_tokens', 0)}, "
                             f"images edited: {edition_cost.get('num_image_edited', 0)}")
                lines.append(f"- **Criticism** — prompt tokens: {criticism_cost.get('prompt_tokens', 0)}, "
                             f"completion tokens: {criticism_cost.get('completion_tokens', 0)}")
                tiebreak_cost = cost.get("tiebreak_drawing_instruction_scoring")
                if tiebreak_cost:
                    tb_p = tiebreak_cost.get("prompt_tokens", 0)
                    tb_c = tiebreak_cost.get("completion_tokens", 0)
                    lines.append(f"- **Tiebreak Drawing Instruction Scoring** — prompt tokens: {tb_p}, "
                                 f"completion tokens: {tb_c}")
                lines.append("")

        # Cost summary table
        lines.append("---\n")
        lines.append("## Cost & Performance Summary\n")
        has_judge = any(c.get("judge_results") for c in sorted_candidates)
        has_tiebreak = any(c.get("cost", {}).get("tiebreak_drawing_instruction_scoring") for c in sorted_candidates)
        header = "| Candidate | Rank | Critic Score |"
        sep = "|---|---|---|"
        if has_judge:
            header += " Judge Score |"
            sep += "---|"
        header += " Edition Tokens (P+C) | Criticism Tokens (P+C) |"
        sep += "---|---|"
        if has_tiebreak:
            header += " Tiebreak Tokens (P+C) |"
            sep += "---|"
        header += " Total Tokens |"
        sep += "---|"
        lines.append(header)
        lines.append(sep)
        grand_ed_p = grand_ed_c = grand_cr_p = grand_cr_c = grand_tb_p = grand_tb_c = 0
        for candidate in sorted_candidates:
            cand_id = candidate.get("id")
            rank = candidate.get("rank")
            is_best = rank == 1
            critic_results = candidate.get("critic_results")
            judge_results = candidate.get("judge_results")
            cost = candidate.get("cost", {})
            edition_cost = cost.get("edition", {}) if cost else {}
            criticism_cost = cost.get("criticism", {}) if cost else {}
            tiebreak_cost = cost.get("tiebreak_drawing_instruction_scoring", {}) if cost else {}

            id_label = f"#{cand_id}" if cand_id is not None else "?"
            rank_label = "🏆 1 (Best)" if is_best else (str(rank) if rank is not None else "—")
            critic_score = critic_results.get("total_score", "—") if critic_results else "—"

            ed_p = edition_cost.get("prompt_tokens", 0)
            ed_c = edition_cost.get("completion_tokens", 0)
            cr_p = criticism_cost.get("prompt_tokens", 0)
            cr_c = criticism_cost.get("completion_tokens", 0)
            tb_p = tiebreak_cost.get("prompt_tokens", 0) if tiebreak_cost else 0
            tb_c = tiebreak_cost.get("completion_tokens", 0) if tiebreak_cost else 0
            total = ed_p + ed_c + cr_p + cr_c + tb_p + tb_c
            grand_ed_p += ed_p
            grand_ed_c += ed_c
            grand_cr_p += cr_p
            grand_cr_c += cr_c
            grand_tb_p += tb_p
            grand_tb_c += tb_c

            row = f"| {id_label} | {rank_label} | {critic_score} |"
            if has_judge:
                judge_score = judge_results.get("total_score", "—") if judge_results else "—"
                row += f" {judge_score} |"
            row += f" {ed_p}+{ed_c} | {cr_p}+{cr_c} |"
            if has_tiebreak:
                tb_label = f"{tb_p}+{tb_c}" if tiebreak_cost else "—"
                row += f" {tb_label} |"
            row += f" {total} |"
            lines.append(row)

        # Totals row
        grand_edition = grand_ed_p + grand_ed_c
        grand_criticism = grand_cr_p + grand_cr_c
        grand_tiebreak = grand_tb_p + grand_tb_c
        grand_total = grand_edition + grand_criticism + grand_tiebreak
        totals_row = f"| **Total** | — | — |"
        if has_judge:
            totals_row += " — |"
        totals_row += f" **{grand_ed_p}+{grand_ed_c}** ({grand_edition}) | **{grand_cr_p}+{grand_cr_c}** ({grand_criticism}) |"
        if has_tiebreak:
            totals_row += f" **{grand_tb_p}+{grand_tb_c}** ({grand_tiebreak}) |"
        totals_row += f" **{grand_total}** |"
        lines.append(totals_row)
        lines.append("")

        # Tie-breaking section — only rendered when tiebreak was triggered
        tied_candidates = [c for c in sorted_candidates if c.get("drawing_instruction_judge_results") is not None]
        if tied_candidates:
            lines.append("---\n")
            lines.append("## Tie-Breaking: Drawing Instruction Scoring\n")
            top_score = sorted_candidates[0].get("critic_results", {}).get("total_score") if sorted_candidates else None
            lines.append(
                f"**{len(tied_candidates)} candidates** shared the top critic score "
                f"(**{top_score if top_score is not None else 'N/A'}**). "
                "A secondary evaluation of their drawing instructions was performed to select the best.\n"
            )

            # Summary table of drawing instruction scores
            lines.append("| Candidate | Drawing Instruction Score | Selected as Best |")
            lines.append("|---|---|---|")
            for cand in tied_candidates:
                cand_id = cand.get("id")
                di_res = cand.get("drawing_instruction_judge_results")
                di_score = di_res.get("total_score", "N/A") if di_res else "N/A"
                is_winner = cand.get("rank") == 1
                winner_label = "✅ Yes" if is_winner else "No"
                lines.append(f"| #{cand_id} | {di_score} | {winner_label} |")
            lines.append("")

            # Per-candidate drawing instruction criteria detail
            for cand in tied_candidates:
                cand_id = cand.get("id")
                is_winner = cand.get("rank") == 1
                di_res = cand.get("drawing_instruction_judge_results")
                di_total = di_res.get("total_score", "N/A") if di_res else "N/A"
                header_suffix = " — ✅ SELECTED" if is_winner else ""
                open_attr = " open" if is_winner else ""
                lines.append(f"<details{open_attr}>")
                lines.append(f"<summary><b>Candidate #{cand_id} Drawing Instruction Evaluation{header_suffix} (Score: {di_total})</b></summary>\n")
                lines.append(f"**Drawing Instruction:**\n{cand.get('drawing_instruction', '_N/A_')}\n")
                if di_res:
                    criteria_eval = di_res.get("criteria_evaluation") or []
                    if criteria_eval:
                        lines.append("| Criteria | Judgement | Points | Explanation | Evidence |")
                        lines.append("|---|---|---|---|---|")
                        for c in criteria_eval:
                            cid = str(c.get("criteria", "N/A"))
                            c_judgement = str(c.get("judgement", "N/A")).lower()
                            icon = "✅" if c_judgement == "pass" else ("❌" if c_judgement == "fail" else "⚪")
                            points = c.get("points", "N/A")
                            expl = str(c.get("explanation", "")).replace("\n", " ").replace("|", "\\|").strip()
                            evidence = str(c.get("evidence", "")).replace("\n", " ").replace("|", "\\|").strip()
                            lines.append(f"| `{cid}` | {icon} **{c_judgement.upper()}** | {points} | {expl} | {evidence} |")
                        lines.append("")
                lines.append("</details>\n")

            # Tiebreak token cost — stored in the winner's cost ledger
            winner = next((c for c in tied_candidates if c.get("rank") == 1), None)
            if winner:
                tb_cost = winner.get("cost", {}).get("tiebreak_drawing_instruction_scoring")
                if tb_cost:
                    tb_p = tb_cost.get("prompt_tokens", 0)
                    tb_c = tb_cost.get("completion_tokens", 0)
                    tb_total = tb_cost.get("total_tokens", 0)
                    lines.append(
                        f"**Tiebreak Evaluation Cost** (across all {len(tied_candidates)} tied candidates) — "
                        f"prompt tokens: {tb_p}, completion tokens: {tb_c}, total tokens: {tb_total}\n"
                    )

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
