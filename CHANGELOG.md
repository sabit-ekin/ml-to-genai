# Change log

What changed in the course, for people who teach or study from their own copy. Only changes you would notice are listed; the [commit history](https://github.com/sabit-ekin/ml-to-genai/commits/main) has every change.

- **To update your copy**, follow [Keep your copy up to date](README.md#keep-your-copy-up-to-date).
- **To hear about new versions**, press **Watch → Custom → Releases** at the top of the [repository](https://github.com/sabit-ekin/ml-to-genai). A [release](https://github.com/sabit-ekin/ml-to-genai/releases) closes each month that brought changes.
- **Section numbers** are the ones in use when the entry was written. If you teach from a copy, read the corrections first; each group links to the commit with the exact changes.

## Since the December release

[All changes since v2026.12](https://github.com/sabit-ekin/ml-to-genai/compare/v2026.12...main)

- **Make it yours:** the toolbar is now faded while it is not in use, and comes back in full under the mouse or with a tap. Readers can also pick always shown, see-through or almost gone.
- **Slides:** the top bar now always shows, also in full screen, with the slide below it. In full screen its button in the toolbar (or the ••• menu, where the toolbar has no room for it) hides it; it then appears only when the mouse reaches the top edge. On an iPad the toolbar stands below the slide instead of on it.
- **Slides:** the chapter, section and subsection titles have more room in the top bar. Overview, Speaker notes, Tools, Full screen and the Notes | Slides switch are in the toolbar only, and come back to the top bar while the toolbar is hidden.
- **Toolbar:** the ••• menu is shorter. It no longer repeats what has its own button in the toolbar. Shapes, Text and Eraser now have the small arrow that marks a tool with options, and the eraser's icon is half filled when it removes part of a stroke and fully filled when it removes whole strokes.
- **Drawing:** marks you have selected can be grouped, so that one click picks, moves, resizes or copies them together, and ungrouped again (Ctrl or ⌘ G, with Shift to ungroup).
- **Drawing:** closed shapes can be filled with a color, see-through or solid: in the options of the Shapes tool, or under Style for a shape you have picked, also one recognized from your drawing. Axes now come with a grid; the Grid button takes it away. The menu of a picked shape no longer covers its handles when the shape is tilted.
- **Laser pointer:** a fourth kind of line, the shooting star, is thick at the laser's point and gets narrower toward its tail.
- **Presenter view:** an Exit button goes back to the slides. Before, there was no way out of it when the site ran from an icon on an iPad's Home Screen.

## December 2026

Site version in this release: 202612311538. The course grew from 53 to 103 sections, and Chapters 1 to 13 are now complete.

[All changes since the end of November](https://github.com/sabit-ekin/ml-to-genai/compare/0b011dd4759b0456184025800dc2911f89734620...v2026.12)

### If you keep a copy

- **Chapters were renumbered** at the start of the month. Section files, and the ids of slides and exercises inside them, carry the new numbers, so older links into a copy may no longer fit.

  | In November | Now |
  |---|---|
  | 7 Neural network training, 8 Deep learning optimization | 7 Training neural networks |
  | 9 Generalization and model selection | split between 4 (cross-validation, ridge and lasso, bias and variance) and 8 Generalization in deep networks |
  | 10 Deep learning architectures | 9 |
  | (new) | 10 Reinforcement learning |
  | 11 Attention and transformers, 12 Large language models | 11 Transformers and large language models |
  | 13 Generative models, 14 Multimodal and agentic AI | 12, 13 |

- **Two sections were merged into others:** the forward pass into 6.2, and overfitting into 4.12.
- **The repository was renamed** to `ml-to-genai`. The course is at <https://sabit-ekin.github.io/ml-to-genai/>; the old site address no longer works.
- **The look changed.** Text is in Noto Sans, the standard page is plain white, and the menu is a Contents panel on the left.

### Corrections to the content

**Chapters 1 to 13** ([910a823](https://github.com/sabit-ekin/ml-to-genai/commit/910a823), December 7)
- 1.7: an Elo expected score counts a tie as half a win; it is the chance of winning only when there are no ties.
- 1.8: the cost formula now divides by a million, because prices are per million tokens.
- 2.1: a determinant near zero does not by itself make an inverse blow up; the condition number is the right measure.
- 2.5: for continuous data the likelihood is a density, not a probability.
- 4.12: the gap between training and validation error is a sign of variance, not the variance term itself.
- 6.1: the proof that no line solves XOR uses ≥ 0, to match a neuron that outputs +1 at exactly 0.
- 8.2: the peak at the threshold needs a nearly singular matrix, as random features give; the conditions are now stated.
- 10.3: the exact conditions on the step sizes of Q-learning.
- 10.5: the discount factor in REINFORCE, and a baseline that leaves out the action's own reward.
- 11.8: the RLHF objective is averaged over the training prompts.
- 13.2: LLaVA and LLaVA-1.5 are told apart; 13.3: product quantization adds squared distances.

**Chapter 11** ([6d39000](https://github.com/sabit-ekin/ml-to-genai/commit/6d39000), December 3)
- Where the name GPTQ comes from, the dates of Llama 3 and Whisper, and the training cost of the 2017 models.
- Notation in distillation (11.8), efficient inference (11.10) and reasoning models (11.11).

**Chapters 1 to 13** ([25f1044](https://github.com/sabit-ekin/ml-to-genai/commit/25f1044), December 21)
- 1.13: which companies get the lower cap on fines under the EU AI Act.
- 4.7: with k = 1, training accuracy is perfect only if no two identical inputs carry different labels.
- 4.9: more trees make a forest's vote steadier; they do not always lower the test error.
- 6.1: the perceptron also updates on a point that lies exactly on the boundary.
- 6.3: when a "dead" ReLU unit can come back, and when it cannot.
- 7.2: with a constant step, mini-batch descent keeps bouncing only while the mini-batch gradients disagree at the minimum.
- 7.5: the He initialization for leaky ReLU.
- 8.3: what the 90% of a conformal interval is an average over.
- 9.4, 9.8: corrected numbers in the practice answers and the worked loss.
- 9.6: Dice and IoU always agree on one mask, but their averages over classes can disagree.
- 11.13: a dense model needs one multiplication and one addition per parameter for each token.

**Chapters 1 to 13** ([5db9ad5](https://github.com/sabit-ekin/ml-to-genai/commit/5db9ad5) and [966e463](https://github.com/sabit-ekin/ml-to-genai/commit/966e463), December 27)
- 1.13: a first appeals-court ruling in the United States on copying for AI training.
- 4.2: the exact limit on the learning rate, also with momentum.
- 5.3: a hop between core points may be equal to ε, not only shorter.
- 8.1: weight decay 0.3 alone ends near a validation loss of 0.53, not 0.4.
- 8.2: bias can rise again past the threshold; it does not always keep falling.
- 12.1: mode seeking is an analogy for the missing modes of a GAN, not their explanation.
- 12.2: binary cross-entropy is an exact log-likelihood only when every pixel is 0 or 1.
- Chapters 9 and 13: the PyTorch, Hugging Face and agent listings were run, seven bugs were fixed, and each listing names the versions it was tested with.
- Practice: questions that ask for an order accept every right order.

**Smaller ones**
- 1.6: Social Security numbers are confidential data in the university's classification, not critical ([c6ab801](https://github.com/sabit-ekin/ml-to-genai/commit/c6ab801)).
- 3.2, 5.2, 10.2: the simulations now show what the text says ([a5991c5](https://github.com/sabit-ekin/ml-to-genai/commit/a5991c5)).
- Playgrounds: corrected statements in the labs, each of which now says what it simplifies ([79cefef](https://github.com/sabit-ekin/ml-to-genai/commit/79cefef)).

### New sections

- **Chapter 1:** 1.8 model APIs, 1.9 agent platforms, 1.11 GitHub, 1.13 AI policy and law
- **Chapter 3:** 3.6 scoping a project
- **Chapter 4:** 4.14 messy data, 4.15 explaining predictions
- **Chapter 5:** 5.1 k-means, 5.2 hierarchical clustering, 5.3 DBSCAN, 5.4 Gaussian mixtures
- **Chapter 7:** 7.8 federated learning and differential privacy
- **Chapter 8:** 8.1 dropout, early stopping and augmentation, 8.3 calibration
- **Chapter 9:** 9.4 physics-informed networks, 9.5 transfer learning, 9.6 detection and segmentation, 9.7 time series, 9.8 self-supervised learning, 9.9 deployment
- **Chapter 10:** Reinforcement learning, all six sections (self-study)
- **Chapter 11:** Transformers and large language models, all 13 sections
- **Chapter 12:** Generative models, all six sections
- **Chapter 13:** Multimodal and agentic AI, all seven sections

Chapters 4 and 5 were rebuilt with many more figures, and Chapters 6 to 9 gained 19 simulations.

### New for studying

- **Practice** in every section: ten self-check questions, a prompt for making more with your own chatbot, and a Mixed review for each part of the course.
- **Playgrounds:** 29 full-page labs, with scenarios, tutorials and references.
- **World of neurons:** a 3D neural network to fly through, opened from the home page.
- **AI Atlas:** a map of the concepts, with learning paths and a map of the whole AI field.
- **Resources:** videos, courses, papers and tools by topic.
- **Core and Optional** tags and reading times on every section.
- **Ask or comment** on every page, with public answers in GitHub Discussions.
- **Search** that understands questions and also finds labs and glossary terms.
- **Make it yours:** colors and paper patterns, and switches that hide practice, Python or references.

### New for teaching

- **Presenter window** with the slide, the next slide, speaker notes and a timer. Every teaching slide has speaker notes.
- **Drawing tools on every page:** pen, pencil, highlighter, shapes, text, ruler, axes, laser, selecting and moving marks, and pasting pictures.
- **Class timer**, and copying any part of the page as a picture.
- **Slides show everything at once** by default; the stairs button turns step-by-step reveal back on. Solutions of worked examples stay hidden until you open them.
- **Printing** redone: one full slide per page, also on iPad, and notes with or without solutions.
- **[Teaching with this site](https://sabit-ekin.github.io/ml-to-genai/#teach):** sample paths through the course.

## November 2026

The first public version, with 53 sections: Chapters 1 to 4 and 6 to 10 in their first numbering, and half of Chapter 5. It had notes and slides from one source, simulations, Python that runs in the browser, graded exercises, the pen and printing. The text and figures are under CC BY 4.0 and the code under the MIT License.
