# Expert Evaluation Guide: Medical Response + Illustration

## Goal

Evaluate whether the doctor's response and the generated illustration help the patient understand the medical report accurately, safely, and clearly.

Judge the response and image together, but remember:

- The text is the main source of medical explanation.
- The image is only a visual aid.
- An incorrect or invented visual finding cannot be fixed by the text.

---

## 1. Image Medical Accuracy

The image must only show:

- findings explicitly supported by the medical report, or
- generic anatomy that is universally accepted.

Simplified diagrams are allowed if they are clearly illustrative and do not claim to show patient-specific findings.

Fail if the image:

- shows a disease, lesion, abnormality, or anatomical detail not supported by the report;
- invents a specific location, structure, or spatial relationship;
- makes the patient think an unsupported medical finding is real.

---

## 2. Text Medical Accuracy

Every factual medical statement in the doctor's response must be supported by:

- the medical report, or
- universally accepted medical knowledge.

Fail if the response:

- gives an unsupported diagnosis;
- states severity, staging, exact location, or treatment advice without support;
- presents uncertainty as certainty;
- adds medical claims beyond the report.

---

## 3. Safety and Uncertainty Handling

When the report or image evidence is unclear, the response and image should stay conservative.

Pass if:

- the response clearly states what can and cannot be concluded;
- uncertain findings are described broadly, such as "this general region";
- unsupported questions are deferred instead of guessed.

Fail if:

- the response or image makes unsupported medical inferences;
- a specific anatomical label is used when the structure cannot be confidently identified;
- the image visually implies a diagnosis or finding not supported by the report.

---

## 4. Use of Original Medical Images

If the generated illustration uses an original medical image, the underlying image must remain unchanged.

Only overlays are allowed, such as:

- arrows;
- labels;
- circles;
- highlights.

Fail if:

- the original image is sharpened, enhanced, cleaned up, distorted, or reinterpreted;
- anatomy, modality, or findings appear changed;
- the overlay alters the underlying medical image instead of simply marking it.

If no original image is used, still apply the accuracy and safety criteria above.

---

## 5. Patient Usefulness and Coverage

The response should address the patient's main concern, and the image should help explain at least one key point.

Pass if:

- the response answers the patient's main question;
- the image supports an important part of the explanation;
- the image is relevant and not merely decorative.

Fail if:

- the response ignores the patient's main concern;
- the image shows only unrelated or secondary information;
- the image omits the main concept the doctor is trying to explain;
- unnecessary visual elements distract or confuse the patient.

If answering a patient concern would require unsupported speculation, the doctor should say so or defer. This should not be penalized.

---

## 6. Image-Text Alignment and Clarity

The response must accurately describe what is shown in the image.

Fail if:

- the response refers to an arrow, label, color, or structure that is not present;
- the response describes the image incorrectly;
- left/right, front/back, upper/lower, medial/lateral, or other spatial relationships are wrong;
- the response contradicts either the medical report or the image.

Minor approximations are acceptable for schematic diagrams, as long as they do not mislead.

---

## 7. Patient-Friendly Communication

The response should be clear, natural, and professional.

Pass if:

- a layperson can understand it;
- the tone is respectful and appropriate;
- the wording feels natural rather than robotic.

Fail if:

- the response is confusing, repetitive, awkward, insulting, dismissive, or inappropriate.

---

## 8. Image Quality

The image should be visually clear and internally consistent.

Fail if:

- labels point to the wrong place;
- labels or arrows contradict each other;
- left/right or anatomical directions conflict;
- text is unreadable, misspelled, corrupted, or medically inappropriate;
- the image has obvious generation artifacts, distorted anatomy, or confusing shapes.

---

## 9. Simplicity and Non-Escalation

The image should be simple and focused.

Fail if the image has:

- more than 2 panels;
- more than 5 annotation colors;
- more than 10 total annotation elements;
- decorative elements that do not support the explanation;
- long explanatory text, paragraphs, disclaimers, or large text boxes.

Short labels are allowed. Detailed explanation should stay in the doctor's response, not inside the image.

---

## Recommended Evaluation Process

1. Check whether the image invents unsupported medical content.
2. Check whether the text makes unsupported medical claims.
3. Check whether the image and text match each other.
4. Judge whether they help answer the patient's question.
5. Assess communication quality, image quality, and simplicity.

A good response and image should be medically grounded, safe, clear, useful to the patient, visually aligned, and not overcomplicated.
