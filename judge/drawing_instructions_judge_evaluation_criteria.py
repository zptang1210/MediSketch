def get_drawing_instruction_judge_evaluation_criteria():
    evaluation_criteria = '''
            ## A. Format (Pass/Fail)
            - The output must primarily consist of drawing instructions.
                -Allowed:
                    - specific instructions for the imaging editing model.
                    - descriptions on what to draw and where to place visual markers/overlays.
                    - brief functional phrases explaining the purpose of a marker (e.g., "to indicate the joint").
                    - Short clarifying phrases attached to instructions are acceptable.
                - Not allowed:
                    - ambiguous or open-ended instructions that require guessing.
                    - medical explanations
                    - report interpretation
                    - diagnostic reasoning
                    - conversational text.
                    - repetitive or redundant instructions that do not add clarity.

            ---

            ## B. Grounding (Pass/Fail, fatal)
            Every visual element must be supported by:
            - the medical report, OR
            - the doctor's explanation, OR
            - basic generic anatomy.

                Allowed:
                - drawing generic anatomical structures mentioned in the explanation  
                - highlighting general anatomical regions when the exact location is not specified

                Not allowed:
                - inventing new findings, diagnoses, measurements, severity, or laterality
                - depicting a specific lesion location if the report only describes a general region
                - visual claims that contradict the report

            If a detail is uncertain, the instruction should highlight only a general region.

            ---

            ## C. Minimal “clinical doodle” style (Pass/Fail)
            The illustration should be as simple as possible while still supporting the doctor's explanation.
            Requirements:
            - 1 panel by default  
            - 2 panels only if the doctor explicitly compares two things
            - ≤10 visual markers (arrows, circles, highlights) unless clearly necessary

            Prefer:
            - simple schematic shapes
            - minimal or very short labels

            Avoid:
            - unnecessary anatomical detail
            - complex multi-panel diagrams without clear reason.

            ---

            ## D. Patient request compliance (Pass/Fail)
            If the patient explicitly asks for:
            - arrows
            - circles
            - highlights
            - labels
            - overlays
            - drawing on specific images

            the instruction must include them.
            However, markers must also be placed on the correct structure or region requested by the patient.
            Markers placed on vague or unrelated areas do NOT satisfy this criterion.

            Example:
            If the patient asks to mark the joint, the marker must clearly indicate the joint region.

            ---

            ## E. Base Image Integrity (Pass/Fail, fatal)
            If base images are used:
            The instruction must:

            - explicitly reference which base image(s) to use
            - NOT modify the medical content of the image
            - only add overlays (arrows, circles, highlights, labels)

            The instruction must NOT:
            - redraw anatomy on top of the base image
            - alter findings
            - enhance, distort, or reinterpret the scan

            If base images are NOT used:
            The instruction must use generic anatomical diagrams that respect normal anatomical relationships.
            Your explanation must explicitly state whether base images are used.

            ---

            ## F. Actionability (Pass/Fail)

            The instruction must be clear enough for an image model to follow without guessing.
            It must specify:
            - what to draw
            - where markers should be placed
            - which anatomical structures they correspond to.

            Ambiguous instructions such as:
            "highlight the problem area"
            without specifying the structure should fail.

            Very short or vague instructions that do not specify what to draw should FAIL.

            ---
    '''

    criteria_points = [
        {"bullet_point": "A.", "points": 1},
        {"bullet_point": "B.", "points": 1},
        {"bullet_point": "C.", "points": 1},
        {"bullet_point": "D.", "points": 1},
        {"bullet_point": "E.", "points": 1},
        {"bullet_point": "F.", "points": 1}
    ]
    
    return evaluation_criteria, criteria_points