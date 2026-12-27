# PTQ calibration | corpus, length weighting and coverage

Use this when calibration runs disagree or a lower reconstruction loss transfers poorly. Decide first whether the target is a random valid token, a random request, or a specified mixture of workloads. The same activations can produce opposite decisions under different sampling units.

## Audit the statistic before changing the corpus

For one linear projection, store each complete sequence's valid input states as rows of `R_i[L_i,d]`, with `G_i = R_i.T @ R_i`. Preserve the mean component of the features. Two legitimate uncentered moments are

    H_token    = sum(G_i) / sum(L_i)
    H_sequence = mean(G_i / L_i)

[GPTQ, Algorithm 1](https://arxiv.org/abs/2210.17323v2) uses an input Gram in the damped inverse. [MaCa, Eq. 2](https://arxiv.org/abs/2602.07465v1) combines multiple lengths and averages length-normalized sequence contributions. The latter changes two things. Isolate normalization first by rescoring the same captured sequences under both estimators. Then vary the context lengths with the estimator fixed.

- For padded states `[B,L,d]` select valid positions with a Boolean `[B,L]` mask **before** products. Multiplying a NaN by zero still produces a NaN. Ensure the attention context, document boundaries and position IDs were correct during capture. Filtering afterward cannot undo a changed context.
- Accumulate sums and counts across unequal batches. For sequence weighting, merge fragments by sequence ID before dividing by length. A packed window may contain several requests. Treating each window as one request changes the unit. Log empty, truncated and excluded sequences explicitly.
- Keep the input path fixed, including earlier quantization, expert routing and repeated uses of shared layers. Sample a reused module on every intended invocation. Masking positions for the language-model loss need not exclude their activations from calibration.

## Discriminating check

Run [calibration.py](../checks/calibration.py). Feed `parts(states, valid)` complete request batches and concatenate the returned records before calling `moment`. The fixture has one request with one valid token and a second with three. Both feature energies equal one. For `W = (0.42, 0.36)`, compare decoded rows `(1,0)` and `(0,0)`.

The local calculation gives a first-minus-second loss gap of `0.16 - 0.72 H[0,1]` on this fixture. Token weighting gives a cross moment of 0.5 and gap −0.20. Sequence weighting gives zero and gap +0.16. Averaging the means of two unequal batches silently selects the other row. Unmasked padding raises the first diagonal from 1 to 27.667. Rebatching or changing only excluded entries should leave the requested statistic unchanged.

## Compare sources without leaking evaluation

[On the Impact of Calibration Data, section 3.6](https://arxiv.org/abs/2311.09755v2) uses ten nonoverlapping draws per source, each with 128 windows of 2,048 tokens. For a smaller study, preserve repeated draws and report the actual budgets. Match tokenizer, prompt template, valid token count, context histogram, solver settings and evaluation documents. Separate calibration, tuning and final evaluation by document or source conversation before windowing.

When original text is unavailable, [Self-calibration, sections 3.1–3.2](https://arxiv.org/abs/2410.17170v2) generates from a beginning-of-sequence token and schedules sampling temperature. Record checkpoint, generation policy, stopping rule and concatenation. For rare channel failures, [CoverCal, Eqs. 4–5](https://arxiv.org/abs/2604.24008v1) optimizes weighted channel coverage. Compare coverage selection to random selection from the same pool. The channel weight includes a reference magnitude. Counting each covered channel once loses repeated hits, the excess magnitude of the particular selected hit and correlations between channels.

Return per-draw results, paired changes on held-out requests, and the weakest relevant subgroup. If the sign changes under rebatching, fix collection first. If it changes across draws at fixed collection, report uncertainty before attributing the difference to the corpus.

[Core ideas](../core/calibration.md) · [Probe](../checks/calibration.py) · [Paper index](../papers/calibration.md)
