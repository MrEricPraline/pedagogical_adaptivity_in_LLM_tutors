# Double-coding guide — weakest-aspect justifications (20% subsample, n = 99)

## What you are doing
Each row of your coding sheet is one educator's answer to the prompt *"What is the weakest aspect of this plan and why?"*, written in Spanish or English. For each row, decide which of the eleven codes below the text **explicitly** raises, and enter `1` in that code's column. Leave the others blank or `0`. A text may receive several codes; most receive one to three. Use the `notes` column for anything you want to flag for adjudication.

Work independently. Do not discuss rows with the other coder until both sheets are complete. You will not see the automated codes or the case materials; code what the text says, not what the plan probably was.

## General rules
1. **Explicit reference.** Assign a code only when the text names or clearly describes the construct. Do not infer from the case or from what a competent educator would probably have meant.
2. **Meaning, not keywords.** The anchor words listed under each code are cues, not rules. A text that says *"no repite nada, y eso es lo que falla"* is not monotony. Negation, irony and quotation of the plan's own labels do not trigger a code.
3. **Multi-label.** One sentence can raise two codes (e.g. *"el tutor mantiene el mismo rol en las cinco actividades"* is A3 **and** B1).
4. **Quoting the plan's option names** (e.g. *"manipulative engagement"*, *"iterative practice"*) counts as raising the corresponding Family A code only if the text evaluates that choice, not if it merely names it.
5. **When unsure**, leave the code blank and write the doubt in `notes`; disagreements are resolved in adjudication.

## Family A — within the framework (one code per decision point)
- **A1 Content level.** The complexity, depth or difficulty of the content relative to the learner (too advanced, too basic, starts at an analytical level without foundations).
- **A2 Cognitive task type.** The kind of cognitive work asked of the learner (practice, memorising, representation, synthesis, application) and whether it fits. *Repetition of practice* as a task type is A2; *repetition across activities* is B1 (see below).
- **A3 Tutor role.** Degree of guidance, directiveness, scaffolding, control or autonomy granted by the tutor.
- **A4 Engagement mode.** How the learner engages: receptive/passive, manipulative, generative, collaborative; peer interaction.
- **A5 Disciplinary method.** Whether the methodological approach (procedural, empirical, interpretive, creative) fits the subject or the goal.

## Family B — beyond the framework
- **B1 Monotony / sequence variety.** The plan does the same thing across the five activities: same option, same structure, "copy and paste", "cinco veces lo mismo", "en todas las actividades". Requires a cross-activity claim; a single bad choice is not B1.
- **B2 Progression / pacing.** The *shape* of the sequence over time: builds or fails to build, fades or fails to fade support, jumps, stalls, goes too fast, has no evolution. "No hay progresión" is B2 even without B1.
- **B3 Holistic coherence.** Judgments about the plan as a whole (coherent, well structured, everything fits / nothing fits) not tied to one decision point.
- **B4 Prose / specificity / naturalness.** Comments on the plan's language or concreteness: generic, vague, template-like, artificial; also statements that the plan *invents or contradicts the case* (e.g. refers to a "primary instructor" the case does not mention). The claim is about the plan's text, not its pedagogy.
- **B5 Learner-specific personalization.** The plan ignores or misreads this learner's stated goal, situation or named need ("Mia's objective is to…, but the plan…"; "no se adapta a su caso"). Requires reference to something specific about *this* learner, beyond generic difficulty.
- **B6 Affective / motivational fit.** Confidence, anxiety, motivation, insecurity, frustration, self-esteem.

## Frequent boundary cases
- *"Repite el mismo tipo de tarea en las cinco actividades y no avanza"* → A2 + B1 + B2.
- *"El plan ignora que Mia quiere aprender a argumentar"* → B5 (and A2 if it names the task type that should replace it).
- *"Las actividades son genéricas, no personalizadas"* → B4 + B5.
- *"La IA se inventa un profesor principal que no existe"* → B4 (contradicts the case); add A3 if it also evaluates the tutor role.
- *"No genera confianza"* → B6.

## After coding
Send both sheets back. The analysis (`double_coding_analysis.py`) computes agreement per code between the two of you and against the automated coding, and lists the rows to adjudicate. Adjudicate those rows together and record the final code in a third sheet (`coding_sheet_final.csv`, same format).
