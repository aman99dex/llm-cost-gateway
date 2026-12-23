# 0001. The router is a logistic regression on an embedding

## Context
Something has to guess, before the call, whether the small model will be right.

## Decision
Embed the question with a small local model and apply a logistic regression, trained on questions the small
model has actually answered. It gives a probability. Below the threshold, the large model is used. Requests
with tools, images, long prompts or no embedding go to the large model without asking.

`router.json` names the embedding model. The gateway refuses to start with a different one, because
weights for one embedding are noise on another.

## Alternatives rejected
- **Ask a language model which model to use.** Adds a slow, paid call to save on a cheap one.
- **Rules such as prompt length.** Measured: 87.1% correct at 67% of the bill. The router gets 91.2% at 71%.
- **Try small first and let a judge decide.** Pays twice for each hard question.

## Consequences
- 384 multiplications per decision, plus the embedding call.
- The embedding model reads 256 tokens and silently ignores the rest. The gateway checks the reported token count
  and treats a full window as "no estimate", so long prompts go to the large model.
- It recognises kinds of questions, not hard ones (README). New traffic needs new training data.
