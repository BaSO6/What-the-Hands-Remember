# DATA 8014 Project Proposal

Representations of Failure Events for Self-Improving Embodied Agents

Authors: Beibei Liu and Yuhan Wang

BZA proposal deadline: November 6, 2026, 23:59, Asia/Shanghai.

## Files and compilation

- `proposal.tex` is the editable English proposal.
- `references.bib` contains eight verified research references.
- `toy_accuracy_table.tex` contains the native LaTeX table of completed toy results.
- `make_toy_table.py` regenerates the table from the seed-level CSV in `toy_evidence/` using only the Python standard library.
- `iclr2027_conference.sty` and `iclr2027_conference.bst` are the unmodified official ICLR 2027 style files.

Upload these files together to Overleaf, select `proposal.tex` as the main document, and use pdfLaTeX. A local TeX Live installation can compile with:

```sh
latexmk -norc -pdf -interaction=nonstopmode -halt-on-error proposal.tex
```

The PDF has three pages of main text and one page of references. It covers the research question, motivation, relevant work, planned approach, and expected findings required by Section 5 of the course guidelines. Author names are shown because this is an identified course submission. The conference-specific running header is replaced with the course proposal header; the style file itself is unchanged.

Official template source: https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip

## Completed preliminary study and proposed work

Updated November 5, 2026. Section 3 now reports the completed dynamic finite-state toy, including matched-history contrasts, strong neural controls, a conditional information-loss bound, decision costs, and the unresolved shared-prefix policy limitation. The table shows binary checkpoint accuracy, not five-state classification accuracy. Its mean and sample SD are generated directly from the three-seed CSV.

The toy uses a supplied state topology and privileged training annotations for all methods. Controlled pairs fix event timing and condition on successful correction. The results do not establish general graph superiority or physical-robot self-improvement. Sections 4–6 remain planned work: robot manipulation simulation and course-based encoding/regularization have not been completed.

The core study uses simulator state and a frozen manipulation controller. Self-improvement means updating a bounded failure memory across training episodes, then evaluating the resulting decisions on held-out contexts. Perception from RGB and foundation-model fine-tuning are outside the core scope.

The robot simulator choice, future sample sizes, memory caps, milestones, and division of work are proposed arrangements for the authors to review against their actual resources. The course GitHub repository is not configured in this workspace; the source package is ready to add to it.

`toy_evidence/` retains the config, local protocol, conditional proposition, raw seed-level metrics, cost bounds, learning curve, and experiment integrity checks used in the proposal. Full experiment code and models are available in the separately delivered dynamic experiment bundle. The previous proposal is preserved locally in `archive/before_toy_20261105/`.

The course guidelines ask for an AI-use statement in the final project report. Keep a record of AI assistance with proposal drafting, literature verification, and formatting for that later statement. This package has not been submitted to the assignment system or uploaded to GitHub.
