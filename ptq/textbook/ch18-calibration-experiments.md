# Chapter 18. Designing a calibration experiment

[Previous chapter](ch17-calibration-data.md) · [Next chapters](ch19-20-activation-and-kv-cache.md) · [Run the checks](../research_notes/check_calibration_chapter.py)

A team reweights short sequences during post-training quantization. On the same held-out activation vectors the new layer has **6.57% more error** under one evaluation mix and **2.06% less** under another. Both results are correct. Which layer should the team ship?

This lab reconstructs the reversal from a synthetic experiment, then asks how to test a claim about real tasks. Three decisions matter. Which examples get into the calibration set? How much does each token count during fitting? What does a point of improvement mean at deployment? Keep these decisions separate throughout.

The numerical evidence comes from the [fixed-activation fixture](../research_opportunities/pilot/cached_fits.md), [FragCal task tables](../research_opportunities/fragcal/task_panels.md) and selected passages of the linked primary papers. The derivations, sensitivity analyses and proposed controls below are worked examples. No new language model was fitted for this chapter.

## 1. Specify a comparison before drawing data

Let $a$ and $b$ be two calibration procedures for one checkpoint. Let $Y_{art}$ be accuracy in percentage points on task $t$ after fitting procedure $a$ on calibration draw $r$. Both procedures use the same test items. Pair the underlying source draws wherever the comparison allows. With fixed task weights $q_t$ summing to one, report

$$
d_r(q)=\sum_t q_t(Y_{art}-Y_{brt}),\qquad
\widehat{\Delta}(q)=R^{-1}\sum_{r=1}^{R} d_r(q).
$$

For accuracy a positive value favors $a$. For loss use the same subtraction and interpret a negative value as improvement. Publish the sign convention alongside the table. If the tasks and checkpoint are fixed, the average estimates the mean difference over repeated calibration draws for **this checkpoint and this panel** under the chosen sampling procedure. It says little about a new architecture without additional evidence.

Before seeing results, record the baseline, main endpoint, score direction, task weights, deployment constraints, smallest practically relevant gain and exclusions. Declare which data select the procedure and which data estimate its performance. Reusing the final test panel to choose a recipe turns the result into a selection score. A fresh test panel is then needed.

| Intended question | Vary | Preserve within a pair |
|---|---|---|
| Does a weighting rule help on observed activations? | Coefficients on cached vectors | Every vector, grid, solver setting and held-out row |
| Does context change useful activations? | Visible prefix or attention boundary | Scored token IDs and positions where feasible, weighting, backend and evaluation |
| Does question format help beyond content? | Rendering of matched source items | Source topics, token budget, answer exposure and item exclusions |
| Does the gain travel? | Evaluation domain, task family or language | Fitted model, scoring convention and prompts within each comparison |

Excluding a task from the calibration mixture addresses one of these questions. Verifying that no test question appears in calibration addresses another.

## 2. Follow one token from source to solver

### 2.1 A document, a window and a token are different sampling units

Consider two eligible documents of 512 and 2,048 tokens. Draw one uniformly and take one 256-token excerpt. Each document contributes half the expected token count. Concatenate both and use the entire stream once. Their token shares become 20% and 80%. Even drawing a document first does not give equal probability to each of its tokens.

For a document of length $D$ and a contiguous excerpt of length $k$, sample a start uniformly from $1,\ldots,D-k+1$. Position $j$ belongs to a window if its start lies between $j-k+1$ and $j$. Its inclusion probability is

$$
\pi_j=\frac{\max(0,\min(j,D-k+1)-\max(1,j-k+1)+1)}{D-k+1}.
$$

For $D=9,k=3$, the first token appears with probability $1/7$ and the middle token with $3/7$. The probabilities sum to three. Discarding short documents, trimming final blocks, resetting positions and allowing attention across document boundaries all change the experiment.

[PV-Tuning, Appendix H, pp. 24–25](https://arxiv.org/pdf/2405.14852v2#page=24) discusses document excerpts versus packed streams. The [implementation comparison](../research_notes/calibration_followup/PV-Tuning.md) documents an additional exclusion of the final valid offset in one reference loader. [Williams and Aletras, §§3.1–3.6](https://arxiv.org/pdf/2311.09755v2#page=3) use 128 × 2,048 = 262,144 positions per draw and ten disjoint draws per corpus. These counts alone cannot establish independence of source documents.

**Lab record.** Split by source document before making windows. Save document identifiers, chosen offsets, prompt template, token IDs, effective attention masks, discarded tails, duplicates, padding and the count of nonpadding positions that actually reach each accumulator. Use opaque identifiers for any sensitive data. Distinguish scoring tokens from context tokens. A prompt can affect a later answer token even when its own loss is masked.

### 2.2 Equal window weight changes the fitting distribution

Follow [Chapter 17](ch17-calibration-data.md) and let $X_i$ contain the $L_i$ valid activation columns of window $i$. Write $E=W-\hat W$. Fix the vectors and define a normalized family of second moments

$$
H_\alpha=\frac{\sum_i L_i^{-\alpha}X_i X_i^\top}{\sum_i L_i^{1-\alpha}},
\qquad
J_\alpha=\mathrm{tr}(E H_\alpha E^\top)
=\frac{\sum_i L_i^{-\alpha}\|E X_i\|_F^2}{\sum_i L_i^{1-\alpha}}.
$$

The trace identity follows by expanding the squared Frobenius norm. An individual token receives weight proportional to $L_i^{-\alpha}$ and its whole window receives mass proportional to $L_i^{1-\alpha}$. Thus $\alpha=0$ gives equal token weights, $\alpha=1/2$ gives mass proportional to square-root length, and $\alpha=1$ gives equal window mass. A four-window document still counts four times as much as a one-window document under the last rule.

With identical lengths, every $H_\alpha$ is the same in exact arithmetic. This gives a useful implementation check. If scaled versions of the same Gram matrix give different solutions, inspect absolute damping, data types, order of reduction, rounding ties and grid selection. Damping proportional to the mean diagonal scales with the matrix. A fixed additive ridge changes its strength relative to the data when the normalization changes.

[MaCa, §3, Eq. 2](https://arxiv.org/html/2602.07465v1#S3) averages length-normalized sequence moments. Applying such a rule while changing the length distribution can change both the vectors themselves and their weights. Recovering the two contributions takes additional comparisons.

### 2.3 A calibration budget can hide large differences

In [DPQ, Appendix D, pp. 18–20](https://arxiv.org/pdf/2608.21019v1#page=18), r75 includes 96 chosen strings and 32 anchors. The name describes string counts. Suppose, for illustration, the selected strings contain 128 valid positions each and the anchors contain 512 each. Then the selected group supplies

$$
\frac{96\cdot128}{96\cdot128+32\cdot512}=\frac37\approx42.86\%
$$

of valid positions. If each string forms exactly one window and $\alpha=1$, its group mass returns to 75%. This calculation uses hypothetical lengths. The [paper reading](../research_notes/calibration_followup/DPQ.md) also tracks a separate cost of scoring 1,024 candidates before this selection. Count candidate scoring, calibration tokens, recovery steps and test-time generations separately.

## 3. Lab A. Replay a fit on unchanged activation vectors

Open the [81-row fixture](../research_opportunities/pilot/cached_demo.csv) and [runner documentation](../research_opportunities/pilot/cached_fits.md). Each synthetic layer has 128 inputs and 32 outputs. The experiment uses three layers and three streams per layer. Every stream has 65,536 activation rows per topic, A and B. It fits three assignments of short windows crossed with three weighting rules. It uses asymmetric three-bit GPTQ with groups of 32, blocks of 128, 1% mean-diagonal damping, fixed original-weight grids and no activation permutation.

Assign all B rows to windows of 512 and all A rows to windows of 2,048. This gives 128 short windows and 32 long ones. The B fitting mass equals

$$
p_B(\alpha)=\frac{4^\alpha}{1+4^\alpha}
\quad\Rightarrow\quad \tfrac12,\ \tfrac23,\ \tfrac45.
$$

The same 131,072 vectors therefore support three different fitting distributions. Swap A and B for a second assignment. In the third, give each topic equal numbers of tokens under short and long windows. These artificial windows are labels on a cache. No attention computation changes.

### 3.1 Reproduce the reversal

For each topic $t$ with held-out matrix $Z_t$, calculate the relative squared output error

$$
e_t=\frac{\|(W-\hat W)Z_t\|_F^2}{\|W Z_t\|_F^2},\qquad
L(q)=q e_A+(1-q)e_B.
$$

Here $q$ is the **evaluation share of A**. Normalization makes this an average of relative errors. Pooling the two numerators and denominators instead would implicitly weight each topic by its dense output energy. If a denominator vanishes, flag the metric as undefined and report absolute errors.

For each layer and stream, compare equal-window with equal-token fitting via $100[L_{\rm window}(q)/L_{\rm token}(q)-1]$. The table averages those nine paired percentages. Lower is better.

| Short windows assigned to | Topic A | Topic B | Equal topics | 25% A and 75% B |
|---|---:|---:|---:|---:|
| A | −9.76% | +24.16% | +7.31% | +15.76% |
| Balanced | −0.19% | −0.32% | −0.25% | −0.28% |
| B | +23.95% | −10.66% | +6.57% | −2.06% |

The direction of the advantage follows the short topic. Balancing the length distribution shrinks the mean effect. Within a topic the vectors assigned short and long windows can still differ, so the balanced row need not be zero.

### 3.2 Locate a break-even point

For a related question, average the **differences in normalized losses** across the nine pairs before taking any ratios. With B short, equal-window minus equal-token gives $\bar d_A=0.00262590$ and $\bar d_B=-0.00117887$. The average difference vanishes at

$$
q_*=\frac{-\bar d_B}{\bar d_A-\bar d_B}=0.309839.
$$

Under this loss criterion the equal-window fit wins when A receives less than about 31% of the evaluation weight. This boundary uses mean differences. A mean of percentage changes gives each pair an additional factor inversely proportional to its baseline loss, so its exact crossing can differ. Neither quantity determines task accuracy. The opening deployment question still needs workload weights, downstream checks and a cost constraint.

### 3.3 What a real run adds

1. Collect fresh, source-disjoint validation data. Replay the same comparisons on one frozen layer. The three equal-token fits should agree when they receive the same vectors in the same order. Check codes, scales and offsets separately. The fixture's digest covers only codes.
2. For a context test, capture the same scored suffix with long and restricted visible prefixes. Keep suffix positions fixed by construction. Recompute activations with the new attention mask. Include only aligned suffix rows in the moment comparison and report the extra forward work separately.
3. Cross the two contexts with both weighting rules. The interaction is the window-minus-token effect under long context minus that effect under restricted context. A nonzero interaction means the effect of weighting depends on the context intervention. If lengths are all equal within a fit, the weighting contrast is mechanically zero. Keep mixed window lengths in each cell.
4. Record the attention backend actually selected. Repeat identical builds before comparing procedures. A [calibration execution study, Table 4](https://arxiv.org/html/2612.26652v1#S5) reports a 4K-minus-16K retrieval contrast of +48 points with default dispatch and −4 with flash only on one stream. This motivates checking backend sensitivity on additional draws.
5. Rebuild the entire quantized model. Later layers then see activations generated by the quantized prefix. Compare held-out layer losses, end-to-end task results, packed bytes and decode speed. The fixed-cache experiment isolates a mechanism but cannot establish the net gain after this propagation.

## 4. Lab B. Separate topic, format and answer exposure

A calibration set can include benchmark-style questions without ever supplying a label. That still exposes stems, plausible answers, option positions and recurring completion text. An experiment claiming transfer must track both task families and individual items.

### 4.1 Freeze a screening rule

Run the [offline screen](../research_opportunities/overlap/README.md) on structured items before packing. It checks normalized stems, stems with option multisets, held-out completion spans and near stems. For near stems it uses token-set Jaccard similarity, the number of shared distinct tokens divided by the size of their union. Word order and repetition disappear. Changing a single negation or number can leave a high score.

In the synthetic example, six calibration rows against four evaluation rows produce five candidate pairs involving three unique held-out items. Raising the near threshold from 0.8 to 0.9 removes one pair scoring $6/7$, leaving four pairs involving two held-out items. One pair can trigger several flags. A held-out completion found among displayed options does not establish that the correct choice was marked.

Review candidates against original text and freeze decisions before fitting. Have reviewers record full duplicates, shared stems with different options, ambiguous cases, shared completions and unrelated coincidences. Audit a random sample of unflagged items to look for misses. Record unresolved cases and conduct a second analysis treating them as matches. If an evaluation set is sealed, use its approved overlap-screening mechanism or keep it sealed and disclose the unknown overlap.

[FragCal, Table 59, p. 44](https://arxiv.org/pdf/2611.11079v1#page=44) gives [four-seed counts](../research_opportunities/fragcal/overlap_counts.csv) totaling 4 MMLU, 10 ARC-Challenge, 5 ARC-Easy and 22 OpenBookQA question-key matches, plus two HellaSwag completion matches. A match can recur across seeds. These totals cannot establish the fraction of distinct test items exposed.

### 4.2 Why an overlap count cannot correct accuracy

Take a hypothetical test of 1,000 items with eight extra correct predictions from the new procedure. Suppose ten unique test items share verified content. For each item the paired change in correctness is −1, 0 or +1. The ten flagged items can jointly contribute anywhere from −10 to +10. Thus the 990 others can contribute between −2 and +18, giving a change between **−0.202 and +1.818 percentage points** on unflagged items.

This bound concerns the two already fitted models. Removing flagged items from evaluation answers a different question from **replacing exposed calibration items and refitting**. The latter may change predictions on every test item. For a macro-average, perform the calculation by task with the relevant denominator before applying task weights.

### 4.3 Fit matched variants

Use [experiment 2](../research_opportunities/README.md#2-distinguish-format-content-and-answer-exposure) as a pilot. Start with a common training pool split by source document. Construct five arms.

| Arm | Calibration input | What a comparison can tell us |
|---|---|---|
| A | Generic prose | Baseline at the same compute and token budget |
| B | Question-shaped prompts with unrelated facts | B versus A gives a broad format comparison. Match the underlying facts across A and B to isolate rendering. |
| C | Target-style training questions without options | C versus B tests changing content while preserving the shell as closely as possible. |
| D | Same stems with shuffled options and no answer designation | D versus C adds options, length and distractor content. |
| E | Same stems and option order as D with a correct designation | E versus D tests the addition of a marked answer, including any new tokens. |

Where possible use an identical-length neutral marker in D, drawn from a fixed template. To isolate correctness, add a separate wrong-designation arm with the same rendering. A wrong label can still leave the right answer visible in the options. Record both item counts and processed tokens. If rendering changes length, one comparison may preserve item identity while a second matches total tokens using source-matched examples. State which quantity each comparison holds fixed.

Use three new calibration draws, pairing source records across variants within each draw. The base pilot requires $5\times3=15$ builds for one quantizer. Run the screened pools first. If approved for the evaluation protocol, repeat the relevant arms with overlaps retained and again replaced within source and length strata. Keep the evaluation set identical across fits. Then compute a second paired comparison on the common unflagged subset. Report overlap counts, replacements and scores in each case. An improvement confined to the exposed subset gives weak evidence for generalization.

## 5. Lab C. Decompose transfer across tasks

### 5.1 Recover a published mean

Use the [120 paired cells](../research_opportunities/fragcal/70b_pairs.csv) from FragCal’s Llama-3.1-70B W2G128 panel. Subtract Pile-200 accuracy from FragCal accuracy within each method, seed and task. Multiply by 100 for percentage points. For example, [Table 46, p. 34](https://arxiv.org/pdf/2611.11079v1#page=34) gives SignRound V2 on ARC-Challenge at seed 42 as $100(0.562-0.543)=1.9$.

Apply the split defined by [Table 6, p. 7](https://arxiv.org/pdf/2611.11079v1#page=7). MMLU, ARC-Challenge and HellaSwag form the selected three. ARC-Easy and OpenBookQA are the other two recipe sources. The five outside those families are BoolQ, LAMBADA, PIQA, TruthfulQA MC1 and WinoGrande. Call the last group **strict** only in the sense of task membership. The label makes no promise about item overlap.

| Method | Selected three | Other two sources | Strict five | Ten-task mean |
|---|---:|---:|---:|---:|
| [SignRound V2, Table 46](https://arxiv.org/pdf/2611.11079v1#page=34) | 2.300 | 0.4625 | 0.145 | 0.8550 |
| [RTN-opt, Table 48](https://arxiv.org/pdf/2611.11079v1#page=35) | 0.3167 | 0.7875 | 0.030 | 0.2675 |
| [GPTQ, Table 49](https://arxiv.org/pdf/2611.11079v1#page=36) | 3.150 | 3.9625 | 1.210 | 2.3425 |

These are reconstructed changes from displayed cells. For SignRound V2 the ten-task mean is

$$
0.3(2.300)+0.2(0.4625)+0.5(0.145)=0.690+0.0925+0.0725=0.855.
$$

The selected three contribute about 81% of the net gain. The strict-five average answers a narrower question about tasks outside the recipe. GPTQ gains more there, which alone does not tell us which final model is more accurate. Consult [Table 5, p. 6](https://arxiv.org/pdf/2611.11079v1#page=6) for final scores and the published headline averages.

### 5.2 Name the sources of uncertainty

Three-decimal printed accuracies can differ from unrounded values by 0.0005 each. The subtraction therefore admits a worst-case rounding error of 0.10 percentage points under nearest rounding. RTN-opt's strict gain of 0.03 fits inside this envelope. The rounding envelope has no confidence level.

SignRound V2's [strict seed means](../research_opportunities/fragcal/70b_seeds.csv) are +0.10, +0.32, −0.40 and +0.56. These four measurements share one checkpoint and the same held-out panel. If calibration draws are independent, their spread describes variation under that draw procedure. Treating 120 method-by-task-by-seed cells as independent replications would exaggerate precision.

For a new study, preserve the pairing in each resample. Draw calibration streams together across treatments and resample evaluation items within task using the same item indices in both arms and across streams. Cluster items by source when passages are shared. Report conditional uncertainty over streams and items separately. If the goal is generalization to model families, repeat the design across families and show the family-level contrasts. Four seeds are enough to reveal instability but offer poor resolution for tail probabilities.

The [W3 extension, Table 50, p. 36](https://arxiv.org/pdf/2611.11079v1#page=36) uses only seed 42. The printed strict-task changes average −0.384 points for SignRound V2, −0.338 for GPTQ and −0.184 for AWQ. This motivates a repeated width comparison. A causal width interaction needs the same methods, paired streams and comparable builds at each width.

## 6. Choose what the score rewards

### 6.1 Test whether one language dominates a gain

[Calibrating Beyond English, Table 2, p. 7](https://arxiv.org/pdf/2601.18306v1#page=7) reports Llama 3.1 8B GPTQ perplexity under English and multi10 calibration. Mean perplexity across ten Wikipedia languages falls from 21.624 to 18.104. The Xhosa entry moves from 89.283 to 77.444. Its contribution is $(89.283-77.444)/10=1.1839$ of the 3.520 improvement, or **33.6%**. Removing Xhosa leaves an average improvement of about **2.596** over the other nine. All ten displayed values improve.

This arithmetic mean of language perplexities gives each language an equal coefficient but high-perplexity languages room for larger absolute changes. A pooled token score uses $\exp(\sum_t n_t\log(\mathrm{PPL}_t)/\sum_t n_t)$ when each reported perplexity is computed from its own mean token loss under the same scoring conventions. It requires scored token counts $n_t$. Neither score establishes transfer to a language absent from the mixture. A direct test would omit one language during calibration and evaluate it at fixed total budget. The [source note](../research_notes/fast_calibration/Calibrating-Beyond-English.md) explains why comparing GPTQ and AWQ additionally requires matching English reference data and token budgets.

### 6.2 Find where the preferred recipe changes

Suppose a decision maker accepts a linear score $U_\beta=(1-\beta)\,\mathrm{QA}+\beta\,\mathrm{Gen}$, with both components expressed in points. Use [Beyond 4 bits, Table 6, p. 9](https://arxiv.org/pdf/2610.28537v2#page=9) on Llama-3.1-8B with two-bit YAQA.

| Displayed recipe | QA | Generation |
|---|---:|---:|
| Web | 65.1 | 9.6 |
| Reasoning | 62.1 | 26.6 |
| Code | 60.8 | 22.6 |
| Reason+web (0.5/0.5) | 65.7 | 17.8 |
| Webreason (0.7/0.3) | 65.5 | 15.1 |
| All-4 | 65.2 | 20.1 |
| RWI442 | 62.7 | 12.2 |

Comparing reasoning with web alone gives $-3(1-\beta)+17\beta$, which crosses zero at $\beta=0.15$. Neither is the best displayed recipe at that point. The equal reasoning/web blend beats web on both endpoints. Looking at all seven alternatives changes the decision.

- Up to $\beta=5/28\approx0.179$, the equal reasoning/web blend leads. Its advantage over All-4 is $0.5(1-\beta)-2.3\beta$.
- From $5/28$ to $31/96\approx0.323$, All-4 leads. Its advantage over reasoning is $3.1(1-\beta)-6.5\beta$.
- Above $31/96$, reasoning leads. Neighboring choices tie at each boundary.

The check script verifies every alternative at both ends of each interval. Differences are linear, so this also verifies the interior. These cutoffs apply to the displayed, rounded subset. The paper includes more recipes in its wider sweep. A production decision additionally needs a defensible exchange rate between QA and generation, independent evaluation data and an uncertainty estimate. Keep [post-calibration recovery](../research_notes/fast_calibration/Data-centric-recovery.md) as a separate treatment.

### 6.3 Preserving a decision and getting it right

[DPQ, Table 10, p. 16](https://arxiv.org/pdf/2608.21019v1#page=16) gives AWQ SQuAD2 agreement of 0.8558 for r50 and 0.8483 for WikiText. Label accuracy is 0.6324 and 0.6474 respectively. Agreement improves by 0.75 points as accuracy falls by 1.50 points. A reference model can be wrong. Save both reference predictions and labels to count errors preserved, errors corrected and new errors introduced. Here SQuAD2 measures a two-option answerability decision. Open-ended answer quality needs its own test.

## 7. Extend the design to activation and cache quantization

For a weight-only experiment, reweighting frozen inputs isolates how the fitted weights change. If the activation quantizer also changes, write $\hat X=X+N$ following [Chapters 19–20](ch19-20-activation-and-kv-cache.md). Then

$$
WX-\hat W\hat X=EX-\hat W N,
\qquad
\|EX-\hat W N\|_F^2=\|EX\|_F^2+\|\hat W N\|_F^2-2\langle EX,\hat W N\rangle_F.
$$

The interaction can be large even when two methods have similar weight-only error. Evaluate the same validation vectors in four cells crossing dense and quantized weights with dense and quantized activations. Fix the activation scales when isolating the effect of changing weights. Refit those scales only in a separate joint experiment. For cached keys and values, preserve the write history, positions, prompt lengths and decode steps across comparisons. Under teacher forcing the continuations match. Under free generation a changed early token can alter every later state. Report these two protocols separately.

## 8. Exercises and reproducible checks

From the directory containing `ptq/` run the [standard-library checker](../research_notes/check_calibration_chapter.py) with Python 3.10 or later.

```powershell
python -B ptq/research_notes/check_calibration_chapter.py
```

It reads the cached results and FragCal tables, runs the synthetic overlap screen at two thresholds and recomputes the worked numerical comparisons. It uses locally transcribed cells for the language, recipe and agreement examples. It does not download data, re-extract PDFs or fit models.

1. **Weighting.** Halve the short-window length to 256 while retaining 2,048-token long windows and equal topic token counts. What is the short group's fitting mass for $\alpha=1/2$ and $\alpha=1$?
2. **Transfer.** A deployment gives 80% weight to the strict five and the remaining 20% uniformly to the five recipe-source tasks. Recompute the SignRound V2 W2 change.
3. **Choice of objective.** At $\beta=0.25$, how many points does the winning displayed recipe gain over reasoning? How does the answer change if QA must be at least 65.5?
4. **Experimental unit.** A procedure improves on four streams of one model while all builds use the same test questions. Which part of the variation can those four paired differences measure? Design a test for a new model family.

### Answer key

1. The ratio of lengths is eight, giving $\sqrt8/(1+\sqrt8)\approx0.7388$ and $8/9\approx0.8889$.
2. The recipe-source mean is $(3\times2.3+2\times0.4625)/5=1.565$. The weighted change is $0.8(0.145)+0.2(1.565)=0.429$ points.
3. All-4 scores 53.925 against 53.225 for reasoning, a 0.700-point gain. With the QA constraint, only Reason+web and Webreason qualify. Reason+web leads at 53.725.
4. The streams describe variation from calibration draws and any uncontrolled build variation conditional on the checkpoint and questions. Freeze the chosen procedure and task weights, repeat paired draws on independently selected checkpoints from previously unused families, and report each family separately.

