# Final Project Rubrics

This document describes how each final project deliverable will be graded. Point values are percentages of the total project grade (30% of your course grade).

| Deliverable | Due | Points |
|------------|-----|--------|
| Final Presentation (Recording OR Live) | 4/19 or 4/22 | 30 |
| Final Written Report | 4/22 | 30 |
| Code Repository | 4/22 | 10 |
| Q&A and Discussion Participation | Ongoing | 5 |

**Late policy:** Final deliverables are not eligible for late days. Grades must be submitted at the end of the term, so all final project work must be turned in by the posted deadlines.

**Team expectations:** Teams of 2–3 are held to the same point totals as individual projects, but are expected to demonstrate proportionally more breadth — more models compared, more thorough related work, deeper analysis. The contributions statement (see Report rubric) is checked against commit history.

---

## Presentation Rubric (30 pts)

Applies to **both** the Recording Option (due 4/19) and the Live Presentation (due 4/22). You will submit to one or the other, not both.

| Criterion | Excellent (full) | Adequate (half) | Insufficient (0) | Points |
|-----------|-----------------|-----------------|-------------------|--------|
| **Problem & Motivation** — Is the problem clearly stated? Is the real-world relevance conveyed? | Problem is crisp; audience understands *why it matters* within 60 seconds | Problem is stated but motivation is vague or generic | Problem unclear or absent | **/5** |
| **Technical Approach** — Are the methods explained accurately? Does the presenter demonstrate understanding? | Methods explained with enough detail that a classmate could replicate the approach; design choices justified | Methods named but not explained, or explanation contains errors | Methods absent or fundamentally misunderstood | **/5** |
| **Results & Analysis** — Are results presented with appropriate metrics and visuals? Is there honest interpretation? | Clear metrics tied to the problem; thoughtful comparison between approaches; limitations acknowledged | Results shown but no comparison or shallow interpretation | No quantitative results, or results don't connect to the stated problem | **/5** |
| **Communication Quality** — Slides readable, flow logical, pacing appropriate, within time limit (4:30–5:30) | Well-designed slides, natural delivery, good time management | Slides cluttered or too sparse; over/under time by >30s; reads excessively from notes | Incoherent structure, major time violation, unreadable slides | **/5** |
| **Q&A / Depth of Understanding** — Can the presenter answer questions beyond what's on the slides? | Answers demonstrate genuine understanding of choices, tradeoffs, and limitations | Gives partial answers or defers to slides | Cannot answer basic questions about their own work | **/10** |

**Recording option — Q&A criterion:** Since there is no live Q&A, your Q&A score will be based on the quality and depth of your responses to comments and questions posted on your video in the discussion forum. **You/your team must respond to at least two comments.** Thoughtful, substantive responses that demonstrate understanding will receive full credit.

**Live option — Q&A criterion:** Your Q&A score will be based on how you handle questions from the audience and instructors after your presentation.

---

## Written Report Rubric (30 pts)

Your report must use the **ICML 2026 LaTeX template** via Overleaf. Tag your repo `v6-final` and submit the compiled PDF on Canvas.

| Section | What we're looking for | Points |
|---------|----------------------|--------|
| **Introduction & Problem Statement** | Clear problem definition using formal language (inputs, outputs, learning problem). Real-world motivation. Reader knows exactly what you're predicting/classifying/clustering and why. | **/2** |
| **Related Work** | 3+ prior approaches to the same or similar problem. Doesn't just list papers — explains how your work relates to or differs from them. Cites course materials where relevant. | **/2** |
| **Dataset & Preprocessing** | Data source, size, features, and target clearly described. Preprocessing steps (scaling, encoding, splits, handling missing data) documented and justified. EDA figures that reveal something meaningful. | **/6** |
| **Methods & Model Selection** | At least 2 models including a simple baseline. Hyperparameter choices explained (not just defaults). Architecture described precisely for neural networks (layers, activations, optimizer). Design choices connected to course concepts. | **/6** |
| **Training & Evaluation** | Appropriate metrics for the task. Proper train/val/test protocol (no data leakage). Training curves or convergence evidence. Cross-validation or equivalent. | **/4** |
| **Results & Discussion** | Quantitative comparison across models. Visualizations that aid interpretation (confusion matrices, feature importance, loss curves, etc.). Honest discussion of what worked and what didn't. Error analysis or failure cases examined. | **/6** |
| **Ethical Considerations & Limitations** | At least one paragraph addressing potential biases in data or model, who could be affected, and limitations in a deployment context. | **/2** |
| **Writing Quality & Format** | ICML template used correctly. Clear, concise academic writing. Figures labeled and referenced in text. Proper citations. | **/2** |

### AI Disclosure Requirement

Your report must include a brief statement describing what AI tools (if any) were used and for what purpose (e.g., code generation, writing assistance, literature search). This is not graded as a separate criterion, but failure to include the statement when AI tools were used will result in 0 on Writing Quality.

### Contributions Statement (Teams)

Teams must include a brief section listing what each member contributed (data preprocessing, modeling, evaluation, visualization, writing, etc.). This is checked against commit history.

---

## Code Repository Rubric (10 pts)

Your code should be submitted via your GitHub Classroom repo, tagged `v6-final`. Submit the repo URL on Canvas.

| Criterion | Full credit | Partial | None | Points |
|-----------|------------|---------|------|--------|
| **README & Documentation** — README explains what the project does, how to set up the environment, and how to run the pipeline. | A TA can set up and run in <15 min. Includes data access instructions. | README exists but missing key steps | No README or template default | **/2** |
| **Reproducibility** — Can the results be reproduced? | `requirements.txt` or equivalent present. Random seeds set. Running the code produces results consistent with the report. | Dependencies listed but incomplete; some results reproducible | Can't run the code, or results differ dramatically from report | **/4** |
| **Code Organization** — Is the code readable and reasonably structured? | Logical file structure, meaningful names, comments on non-obvious sections. Notebooks have markdown cells explaining each step. | Code runs but is a single monolithic file with no comments | Disorganized, copy-pasted without understanding, or large dead-code blocks | **/2** |
| **Version Control** — Does the commit history show iterative development? | Multiple meaningful commits over time with descriptive messages | Few commits but some history visible | Single commit or history doesn't match the work | **/2** |

---

## Q&A and Discussion Participation Rubric (5 pts)

| Level | Description | Points |
|-------|------------|--------|
| **Full** | Responded to peers' presentations online (≥1 comment on a recorded presentation) AND participated in class discussion during live presentations | **5** |
| **Partial** | Responded to peers online or participated in class only | **3** |
| **None** | No engagement | **0** |

Comments must be substantive — "nice job" does not count. You must ask a real question or give constructive feedback about the methods, results, or presentation. For example, you might identify a part of the analysis that seems particularly interesting and ask a question about it; or you notice that part of the presentation was confusing and ask a clarifying question. Your overall goal should be to improve your own understanding of the project or help your classmates improve their project.
