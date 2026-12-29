# Research questions

[Quantization-Aware Training and Fine-Tuning](README.md)

## [1. Learning scales, clipping and rounding](01-gradients.md#future-work)

1. Which objective should a surrogate approximate at a threshold?
2. Can an estimator be accurate in expectation yet make the wrong code changes?
3. Does the best surrogate depend on the distribution inside a quantization cell?
4. How should a trust mask treat rare but valuable large errors?
5. What is the effective group size for a learned step?
6. Are clipping and offset gradients separately identifiable?
7. When is an oscillating weight useful?
8. Can a learned backward rule handle the first step after reassignment?
9. Should a quantizer fit the present weights or their expected next values?
10. Can a soft-to-hard schedule follow the measured projection gap?
11. When should the optimizer spend a step on assignments instead of weights?

## [2. From block reconstruction to end-to-end QAT](02-reconstruction.md#future-work)

1. Which projections need a global loss after block fitting?
2. Is there a measurable point at which local reconstruction stops helping?
3. When do low-rank weight updates reach the same codes as full QAT?
4. Can a curriculum avoid locking in early rounding errors?
5. Is the two-to-three-bit transition a property of the grid or of the model?
6. Can QAT recover from a cache that is already populated?
7. Which backward computations actually need the rounded forward state?
8. Does preserving a high-precision teacher’s internal basis constrain the student?
9. How does initialization change the apparent scaling law?
10. Does joint training across several bit widths preserve the lowest-precision solution?

## [3. Training with quantized activations, attention and KV states](03-attention.md#future-work)

1. How many trainable degrees of freedom does a rounded state require?
2. When is teacher attention a misleading training target?
3. Which cache transition must the backward pass reproduce?
4. Can an old key receive credit from a rare future read?
5. Can a surrogate preserve both probability mass and useful gradients?
6. When does revisiting a reasoning trace teach the wrong confidence?
7. What should happen when training and rollout round different values?
8. Can a student learn a distribution of cache formats?
9. Does local recovery move error into a later layer?
10. Can we separate recovery of the original model from learning a new task?

## [4. Training binary, ternary and vector-quantized models](04-discrete.md#future-work)

1. When should a floating model commit to a ternary alphabet?
2. Are learned zeros valuable because of their locations?
3. How much learning takes place beneath an unchanged sign?
4. Can a model choose where a third level belongs?
5. Does native ternary training need more dimensions or more examples?
6. Can a binary student inherit general knowledge without inheriting teacher margins?
7. Which shared codewords receive conflicting gradients?
8. Can discrete index changes be made without disrupting the continuous optimizer?
9. Does vector structure help before or after the first gradient step?
10. Should assignments and gains change on different time scales?
11. Can several sign planes learn complementary features?

## [5. Distillation, generated data and reasoning](05-distillation.md#future-work)

1. Which disagreements require a live teacher?
2. At what point are student-generated traces worth using?
3. Can a teacher identify which wrong turns remain recoverable?
4. Should low entropy ever count against a training example?
5. Which parts of the teacher distribution survive a tiny student vocabulary budget?
6. Can a smaller student benefit from a less accurate teacher?
7. Should distillation follow a token, a step or an answer?
8. Can a change of divergence be separated from a change of trajectory?
9. Does a reward update repair precision loss or teach a new strategy?
10. Which capabilities disappear under a narrow reasoning curriculum?

## [6. Fine-tuning a frozen quantized model](06-frozen.md#future-work)

1. Are quantization-sensitive columns also the best ones to train?
2. When can a scale update replace a low-rank update?
3. Can an adapter correct a feature that the base has erased?
4. What does the frozen model contribute to the backward pass?
5. Does the preferred base format depend on the task’s adaptation rank?
6. Can one set of frozen weights support unrelated tasks equally well?
7. Are many narrow adapters better than a few wide ones?
8. Can partially labeled data reveal how much capacity goes to repair?
9. What survives replacement of the quantized base?
10. When is scale-only fine-tuning enough for a native low-bit release?

## [7. Adapter initialization and rank allocation](07-initialization.md#future-work)

1. Should a repair direction be free to move during adaptation?
2. Can the first few gradients predict whether repair will help?
3. Does an identical starting function hide different optimization problems?
4. Can a rank budget rotate between layers as the task changes?
5. Which error directions should be deliberately left unrepaired?
6. Do initial factors survive because they are useful or because they are hard to change?
7. What can be initialized without the original weights?
8. Is a task’s effective adaptation rank a property of its labels?
9. Can the data used for initialization hurt sample efficiency?
10. Which combinations of bit width and rank are genuinely redundant?

## [8. Merging updates into low-bit weights](08-merging.md#future-work)

1. Which task updates can a given decoder absorb exactly?
2. Can a merge preserve the action of an update without preserving its entries?
3. Does a low-rank update survive repeated task additions?
4. How much rank is consumed by lack of headroom?
5. Which notion of a lossless merge survives a second adaptation?
6. Can useful gradients be recovered for a scale that almost never moves?
7. Is the original matrix always the right merge target?
8. Can a learned update preserve several nested widths?
9. When does changing a zero point affect unrelated features?
10. What is the smallest certificate of a successful merge?

## [9. Updating quantized parameters directly](09-direct.md#future-work)

1. What part of the missing update deserves a memory?
2. Can momentum distinguish an old error from a new gradient?
3. How should a discrete transition budget be divided across layers?
4. Can correlated rounding preserve a useful projection exactly?
5. When should a projected optimizer refresh its basis?
6. Does saliency predict the sign of a useful code move?
7. What is the right perturbation size for a quantized objective?
8. Can the same random examples improve both sides of a discrete comparison?
9. Which rare features disappear first when the optimizer state is compressed?
10. What evidence would justify abandoning a master copy?
