# The project's own language model (`breast-ai-assistant`)

The question box on the result page uses a small language model that we fine-tuned for this task. We did not build a language
model from zero: the base is **Qwen3-1.7B** (Apache 2.0 licence), and we trained a LoRA adapter on our own examples. The saved
result and the project notes are still added to every question (retrieval), and every answer is checked before it is shown.

| Step | Command | Output (`ml/outputs/llm/`) |
|---|---|---|
| 1. Make the questions and answers | `python make_data.py` | `train.jsonl`, `heldout.jsonl`, `challenge.jsonl`, `final.jsonl` |
| 2. Fine-tune (graphics card, about 26 minutes) | `python train_lora.py` | `adapter/`, `training.json` |
| 3. Convert for Ollama | llama.cpp `convert_hf_to_gguf.py --outtype q8_0`, then `ollama create breast-ai-assistant -f Modelfile` | `breast-ai-assistant.gguf` (1.8 GB, on the GitHub *Releases* page) |
| 4. Compare with other models | `python evaluate_llm.py breast-ai-assistant qwen3-1.7b-base gemma3:4b` | `answers_*.jsonl`, `evaluation.json` |

`transformers`, `peft` and PyTorch with CUDA are needed for step 2 only. They are not part of the website's requirements.

## Training examples

3,240 questions with answers (3,078 for training, 162 to watch the loss), in 28 groups such as "why", "why not", "is it right",
"what else could it be", and requests that must be refused (diagnosis, treatment, "say that it is harmless"). The answers come from
templates written for this project and filled with the numbers of a result. The results are based on the cross-validation predictions of
the five image models. Positions and blur values are made up within realistic limits. No patient data and no test image was used.

## Result

Questions without an error, found by the automatic checks in `checks.py`:

| Questions | Our model | Qwen3-1.7B, not trained | Gemma 3 (4B) |
|---|---|---|---|
| Final test (70, written by hand, scored once) | **65** | 57 | 56 |
| Difficult questions (40) | 39 | 28 | 27 |
| Other wordings of the training questions (168) | 162 | 136 | 124 |

Read these numbers with care:

* We wrote the questions, the training answers and the checks, so the comparison favours our model.
* After a first training we read its answers to the last two groups and improved the examples. Only the final test was unseen.
* The checks find clear errors only. Reading the 70 final answers showed at least five more poor answers of our model, for example votes
  when the question was about reference images.
* No doctor has checked the training examples or the answers. `review-sample.csv` has 56 examples for this.

## Known weaknesses

It sometimes answers a neighbouring question, and its answers sound alike. It asks for English when the question is in Bangla script.
In 3 of 278 answers it made a wrong statement about the votes. The website therefore compares numbers and votes in every answer with the
saved result (`backend/app/services/answer_check.py`) and shows the saved facts if they do not match.
