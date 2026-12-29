# Research questions

[Post-Training Quantization](README.md)

## [1. Weight-only quantization](01-weights.md#future-work)

1. How much does an irreversible choice really cost?
2. Can a few elimination orders capture most of the benefit of row-specific search?
3. Can a solver decide which weights to revisit before seeing the answer?
4. When must two codes move together?
5. Can calibration determine when to use a robust objective?
6. What can weight normalization recover without activations?
7. Which apparent outliers disappear after a stronger solve?
8. Can a continuous scale optimum certify a finite one?
9. Which FP4 blocks actually need compensation replay?
10. How large is the value of changing a tensor-wide FP4 factor?
11. Do different optimization paths find functionally equivalent models?

## [2. Activation quantization and outliers](02-activations.md#future-work)

1. Is a large feature carrying input information or a nearly constant bias?
2. Can a shared normalization output serve several incompatible consumers?
3. Which shifts survive nonlinearities and residual additions?
4. Can one identify the right unit of protection before observing a spike?
5. What is the smallest intervention that reproduces a useful prefix?
6. Can reassembly preserve the subspace a gate uses?
7. When does concentrating an outlier beat spreading it?
8. Can clipping account for errors shared by both operands?
9. When does a calibration-free scale require a data-dependent exception?
10. Can outlier prevention during training improve an existing model?
11. How should static clipping protect rare but consequential requests?

## [3. Calibration data](03-calibration.md#future-work)

1. Can a calibration set preserve the ranking of quantizers?
2. Which rare events must occur together?
3. What would justify ending calibration early?
4. Can a smaller model select data for a larger relative?
5. How should a multilingual selector count exposure?
6. Can a client contribute useful statistics without exporting examples?
7. How much text can a selector discard before it loses chronology?
8. Can capability selection anticipate a task absent from the pilot?
9. How large is the corpus effect compared with variation between fits?
10. Should calibration minimize expected loss or insure against tail failures?
11. How much of a trajectory must appear in the calibration set?

## [4. Block reconstruction and error propagation](04-reconstruction.md#future-work)

1. Which inherited errors are recoverable after packing?
2. Should different residual directions propagate at different strengths?
3. Can a solver preserve the teacher exactly while updating only sufficient statistics?
4. How much lookahead does a block really need?
5. When does a lower intermediate error destroy useful cancellation?
6. Can sensitivity grouping retain the important cross-output directions?
7. Which first-order signal survives finite changes to a block?
8. Can matched distributions conceal a broken token mapping?
9. Should a low-rank correction repair local or inherited error?
10. Can the next discrete projection be optimized inside a nonlinear channel search?
11. Can reconstruction decide when a calibration example deserves less influence?

## [5. Low-rank error compensation](05-compensation.md#future-work)

1. Does a residual have a stable effective rank across domains?
2. Can a rank budget be assigned to paths through a block?
3. When is preserving a direction better than repairing it?
4. Can a correction survive being quantized itself?
5. Which corrections can be absorbed into the original codes?
6. Is a second correction using fresh information?
7. Can the error from rounded activations be predicted from their codes?
8. Should different heads share the same correction directions?
9. How much covariance estimation does a low-rank repair need?
10. Can a frozen repair generalize across neighboring checkpoints?

## [6. Rotations and equivalent transformations](06-rotations.md#future-work)

1. Which graph symmetries leave the most room for quantization?
2. How much freedom remains at rotary position boundaries?
3. Which directions should fill an unobserved complement?
4. Can an affine transformation be certified safe to fold?
5. Which outliers should a permutation put in the same block?
6. How many stages does a sparse rotation need?
7. Which rotations help after the best possible compensation?
8. Can one basis serve every operating precision?
9. Does a learned rotation redirect errors away from sensitive outputs?
10. Can a basis remain useful through checkpoint updates?

## [7. Vector and additive quantization](07-vectors.md#future-work)

1. How far can a table travel between layers?
2. Is vector orientation a property of the quantizer or the data?
3. How much improvement is lost in additive search?
4. Can codebook learning anticipate the next compensation pass?
5. When should a trellis spend bits on its initial state?
6. Do rotation and curvature weighting really substitute for each other?
7. Can a projector predict the value of a residual table?
8. Which posterior information survives hard decoding?
9. Can an implicit codebook learn its distribution without memorizing layers?
10. Does fine-tuning improve the table or compensate elsewhere?

## [8. Mixed precision and sparse exceptions](08-mixed-precision.md#future-work)

1. Can an allocator know when it must simulate recovery?
2. Which interactions are worth measuring?
3. When can whole columns beat arbitrary exceptions?
4. How much does an exception change the value of its neighbors?
5. Is there a useful certificate for rounding continuous bit budgets?
6. How should a budget respond to distributional disagreement?
7. Can a subspace be selected for repairability?
8. When does a quality predictor need to abstain?
9. Can mixed precision preserve the value of later fine-tuning?
10. Can sensitivity distinguish recoverable mistakes from irreversible ones?

## [9. Binary and ternary post-training quantization](09-binary.md#future-work)

1. Is zero valuable because it removes a weight or because it recenters the others?
2. How much binary capacity should go to the mask?
3. Can a sign assignment be certified locally optimal under real inputs?
4. When does a second plane buy genuinely new values?
5. Can a ternary factorization compete at the same total rate?
6. Does a softened quantizer choose a basin that survives hardening?
7. Do transformer roles predict scale placement beyond familiar decoders?
8. Which token relationships should binary alignment preserve?
9. Is a small precise exception more useful before or after error feedback?
10. Which binary or ternary initialization still matters after recovery?

## [10. Quantizing attention scores and probabilities](10-attention.md#future-work)

1. Can a quantizer guarantee prefix invariance?
2. Which information about values should survive probability rounding?
3. Can the online softmax state be made independent of partitioning?
4. What causes correction factors to fail across lengths?
5. Can selective precision estimate the benefit of a correction?
6. Is there a better invariant than subtracting the mean?
7. What is the best grid for a bounded value space?
8. When does an unbiased score estimator distort retrieval?
9. Which attention errors really require adapting the weights?
10. Does compressed attention amplify a directional error over time?
11. Can the two products compensate for each other's errors?

## [11. KV-cache quantization](11-cache.md#future-work)

1. Can a cache preserve the queries it has yet to see?
2. Which key errors can values repair for every query?
3. What distortion measure survives rotary position changes?
4. When is a shared key sketch safe across query heads?
5. Can precision follow evidence without predicting the question?
6. Is an attention sink valuable for its content or for the mass it absorbs?
7. Can a fixed correction remove a moving key offset?
8. Which cache errors persist after the model writes new tokens?
9. How should a hybrid model divide precision between its memories?
10. What precision does a shared latent deserve?
11. Can training reproduce a cache transition it never sees in parallel?

## [12. Mixture-of-experts quantization](12-experts.md#future-work)

1. When do two expert upgrades reverse each other's value?
2. Which changed routes are worth restoring?
3. Can synthetic coverage provide a confidence interval for a rare expert?
4. Is there a budget-independent scale for expert sensitivity?
5. Can one shared correction survive several plausible routes?
6. How much evidence does a low-frequency specialist deserve?
7. When can pruning and rounding share a loss model?
8. Can expert precision preserve a tiny task without overprotecting it?
9. Does the gate projection deserve bits when the down projection is coarse?
10. Can router adaptation conceal a loss of specialization?
11. When is the nominal bit budget a misleading fairness criterion?

## [13. Quantization of reasoning models](13-reasoning.md#future-work)

1. Can rounding preserve the decision to continue and later stop?
2. Which wrong intermediate steps actually change the answer?
3. Can short trajectories predict rare long-chain failures?
4. What history must the calibration pass preserve?
5. Does the teacher know how to recover from a student error?
6. How can useful reconsideration survive a penalty on reflection?
7. Is nontermination a missing expert or an accumulated loss of evidence?
8. Can we protect a solution family instead of one token sequence?
9. What can be learned from a model that reached the answer but never emitted it?
10. Which failures survive after removing the generation cap?
11. Can the benefit of quantization-aware training be predicted before training?

## [14. Evaluation, generalization and reliability](14-evaluation.md#future-work)

1. Can a proxy choose among plausible quantizers of one checkpoint?
2. Which lost passes should count as a change in capability?
3. Can a measurement correction transfer to a new model family?
4. How should uncertainty combine prompts, calibration draws and decoding seeds?
5. Can preservation of confidence make a model less reliable?
6. How much does a changed margin tell us about a generated answer?
7. Can a compact acceptance screen detect a small localized regression?
8. Which task gains generalize beyond the fragility scan?
9. When does subgroup harm disappear into the aggregate?
10. Can intervention identify which quantized component caused an answer change?
11. When is a quality loss genuinely small enough?
