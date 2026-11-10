# qcrispr

Guide-RNA selection for multiplex CRISPR editing, posed as a quadratic binary
optimization problem and solved several ways, including with QAOA.

Two results, both measured rather than asserted.

**Off-target prediction.** On the refined TrueOT benchmark this scores AUPR
0.5337, from an equal-weight rank average over four components: gradient-boosted
trees and three seeds of a CNN trained on graded read counts. The four published
variants that hold the state of the art, run here from their own released
weights on the same rows, score 0.5380, 0.5350, 0.5270 and 0.4976. Every prior
published tool is at or below 0.237.

That is a dead heat and not a win. Paired against each of the four on identical
rows the difference runs from -0.0065 to +0.0348, and every interval contains
zero under both row-level and sgRNA-clustered resampling. The benchmark cannot
support a finer claim than that from anyone: none of the six pairwise
comparisons among their own four variants is resolvable either, with a median
interval half-width of 0.047 against a published spread of 0.037.

On bulge-containing sites, 27 positives, this scores 0.2859 against 0.2956 for
their best released variant and at most 0.045 for prior tools.

One narrower result survives. At screening depth, where a lab validates the top
k candidates, this ensemble recovers more real sites than their two regression
heads: 99 of 100 positives inside the top 10,000 rows against their 93 and 94,
favoured at six of seven depths and clearing zero at the deeper cuts. Their two
classification heads match it. That metric was chosen after seeing the
benchmark, and the section below states the correction applied and how marginal
the corrected result is.

Combining this ensemble with theirs scores 0.5801, the highest figure measured
anywhere in this work. It beats this project's model alone with Bonferroni-
corrected significance. It is still not distinguishable from theirs, because
+0.042 sits under the benchmark's own 0.047 resolution floor.

Thirteen configurations were evaluated against those 100 positives and the best
was then reported, so the intervals above are read after a selection and are
narrower than they should be. Corrected for that, one improvement survives:
cross-fitting the stage-one feature helps mismatch-only sites, +0.0624
[+0.0051, +0.1293] at eight folds and +0.0754 [+0.0008, +0.1596] at four.
Nothing else does, including two claims earlier commits called established.
The section on selection below has the full accounting, and it is the part of
this file worth reading first.

**The quantum solver does not earn its place.** Across eight instances a
swap-neighbourhood annealer is exactly optimal on all of them in 1.2 s, while
QAOA with the best constraint encoding manages four and takes eight seconds. A
0.1 ms greedy beats QAOA on both hit rate and mean gap. That is reported here
rather than buried, because it is the result.

## How to read this file

Results come first, then the corrections that produced them. Several claims in
here were made, measured again, and withdrawn or reversed; those sections are
kept with their history rather than deleted, because the sequence is the most
useful thing this project produced. Where a section is superseded its heading
says so.

The short version. One read of the benchmark with a configuration selected on
held-out guides gives 0.5334, against 0.535 published and 0.237 for prior
tools. Thirteen interventions were measured; three survive multiplicity
correction. One ordering bug in this repository's own code had reversed three
conclusions that had already been committed.

## What this does that existing tools do not

Every guide design tool scores guides one at a time. CRISPOR, Benchling, IDT,
Guide Picker and the rest rank candidates independently and leave you to take
the top k. The aggregate scores that exist, Elevation-aggregate,
MOFF-aggregate and crispAI-aggregate, collapse one guide's off-targets into a
single specificity number; crispAI's paper states plainly that it scores one
sgRNA at a time.

Nothing scores a *set* jointly. That matters for multiplex editing, where the
risk is not only that each guide cuts somewhere it should not, but that two
guides cut the *same* wrong place, or cut the target close enough together to
delete the span between them. Those are interactions between guides, so no
amount of per-guide ranking sees them.

This tool makes those interactions the objective:

```
minimise   sum_i [ w_off * burden_i  -  w_eff * efficiency_i ] * x_i
         + sum_i<j [ w_shared * shared_loci(i,j) + w_spacing * too_close(i,j) ] * x_i * x_j
subject to sum_i x_i = k
```

The quadratic term is the point. Drop it and the problem is a sort.

## Prior art

Singhal, Maheshwari and Joshi published
[COMET](https://arxiv.org/abs/2607.02622) (arXiv:2607.02622, 2 July 2026),
which formulates multiplex guide selection as a QUBO and compares a
penalty-encoded QAOA against an XY mixer on IBM hardware. If you are reading
this expecting the QUBO-plus-QAOA framing to be new, it is not.

Where this differs:

| | COMET | here |
|---|---|---|
| off-target scores | synthetic | published CFD tables (240 weights) |
| cross-guide coupling | `Q_ij = 0` within a gene | real shared off-target loci |
| initial state | one-hot product state | true Dicke state |
| bulges | not handled | DNA and RNA bulges, validated |
| classical baselines | brute force, constrained annealing | adds greedy, penalty+repair, hardness ranking |

COMET says its 12-qubit instance is classically trivial. This repo agrees
about its own instances and measures how trivial.

## Pipeline

```bash
pip install -e .
python scripts/import_cfd.py <mismatch.pkl> <pam.pkl>   # published CFD weights
qcrispr demo-genome                                      # synthetic test genome
qcrispr validate                                         # enumeration recall
qcrispr candidates --top 8
qcrispr solve --n 14 --k 4 --p 3
qcrispr benchmark --instances 8 --n 14 --k 4
```

`qcrispr/sequence.py` handles FASTA and PAM scanning. `offtarget.py` indexes
every PAM-adjacent protospacer in the genome and aligns guides against it.
`scoring.py` holds the CFD model. `design.py` assembles candidates,
`qubo.py` builds the objective, `solvers.py` has the solvers.

## Results

### Bulge-aware search finds a tenth of sites that mismatch-only search cannot

Roughly a fifth of experimentally measured off-targets involve a bulge, an
insertion or deletion between guide and DNA. A mismatch-only search cannot
represent them at any threshold. They are not scored low, they are absent. In
the published CHOPOFF comparison, Cas-OFFinder and CRISPRitz each missed
thousands of bulge sites at edit distance 2 to 3 for this reason.

Against 159 planted sites with known ground truth:

| site class | mismatch-only | with bulges |
|---|---|---|
| 1 mismatch | 36/36, 100% | 36/36, 100% |
| 2 mismatch | 37/37, 100% | 37/37, 100% |
| 3 mismatch | 32/32, 100% | 32/32, 100% |
| 4 mismatch | 30/30, 100% | 30/30, 100% |
| DNA bulge | 5/12, 42% | 12/12, 100% |
| RNA bulge | 3/12, 25% | 12/12, 100% |
| **overall** | **143/159, 90%** | **159/159, 100%** |

The bulge sites a mismatch-only search does find are coincidence: a bulge site
with few mismatches sometimes still aligns within the mismatch budget.

With at most one bulge the alignment needs no dynamic programming. The only
freedom is which single base to skip, so `offtarget.py` tries every choice and
keeps the best, which is exact and vectorises over the whole genome at once.

### The hand-written scoring model was not close

Before importing the published tables, this repo scored mismatches with a
smooth positional curve encoding "mismatches nearer the PAM are more
disruptive". Against the real 240-cell CFD table:

```
mean absolute error   0.219
max  absolute error   0.828
Pearson correlation   0.485
```

The failure is specific. Published CFD gives retained activity 1.000 for a
guide C against an observed A at position 16, and 0.938 for G against A at
position 20, both PAM-proximal, where the positional curve predicts 0.27 and
0.11. Mismatch identity matters far more than position. The familiar summary
is true on average and wrong cell by cell.

`scripts/import_cfd.py` imports the published tables without calling
`pickle.load`, since unpickling a downloaded file runs arbitrary code by
design. It verifies the file is pure-ASCII protocol 0, rejects every opcode
that can import a name or call a callable, then extracts the literals.

It also resolves a convention trap. A CFD key `rA:dG,1` names the base on the
strand *opposite* the protospacer, so the `d` base is the complement of what
you observe. Reading the observed base directly returns the wrong weight for
every mismatch, and the scores still look plausible. The importer complements
on import so everything downstream shares one convention.

### The quantum solver loses, and so does almost every other solver

One instance, 14 candidates choose 4, published CFD scoring:

| solver | energy | gap | feasible | time |
|---|---|---|---|---|
| brute force | −2.36943 | 0 | yes | 1.9 ms |
| **greedy** | **−2.36943** | **0** | yes | **0.1 ms** |
| penalised annealing | −0.00630 | +2.36 | yes | 254 ms |
| constrained annealing | −2.36943 | 0 | yes | 1.2 s |
| QAOA, penalty + X mixer | +21.05817 | +23.43 | **no** | 17.8 s |
| QAOA, penalty + X + repair | −2.36943 | 0 | yes | 17.8 s |
| QAOA, Dicke + XY mixer | −2.36943 | 0 | yes | 23.2 s |

A single instance overstates greedy, though. Across eight instances drawn from
the real candidate pool, 14 candidates choose 4:

| solver | optimum | feasible | mean gap | mean time |
|---|---|---|---|---|
| brute force | 8/8 | 8/8 | 0 | 1.6 ms |
| greedy | 6/8 | 8/8 | +0.114 | 0.1 ms |
| penalised annealing | 0/8 | 8/8 | +1.096 | 248 ms |
| **constrained annealing** | **8/8** | 8/8 | **0** | 1.2 s |
| QAOA penalty + X, p=2 | 0/8 | **0/8** | +40.68 | 4.7 s |
| QAOA penalty + X + repair, p=2 | 6/8 | 8/8 | +0.114 | 4.7 s |
| QAOA Dicke + XY, p=2 | 2/8 | 8/8 | +0.119 | 6.0 s |
| QAOA penalty + X, p=3 | 0/8 | **0/8** | +35.33 | 6.4 s |
| QAOA penalty + X + repair, p=3 | 6/8 | 8/8 | +0.114 | 6.4 s |
| QAOA Dicke + XY, p=3 | 4/8 | 8/8 | +0.147 | 8.0 s |

Greedy is not always optimal, so the instances do discriminate a little. The
constrained annealer is, on all eight, roughly 6,700 times faster than the
best QAOA configuration. Going from depth 2 to depth 3 raised the XY mixer's
hit rate from 2 to 4 but also raised its mean gap, which is what a small
sample of a noisy optimiser looks like rather than a trend. Repairing the
penalty encoding reproduces greedy's numbers exactly, at 47,000 times the
cost, because repairing a near-random bitstring is itself close to running
greedy.

Three things in that table are worth more than the quantum result.

The penalty-encoded QAOA put only 40% of its amplitude on feasible states and
returned an invalid three-guide set. The XY mixer, which conserves Hamming
weight by construction, stayed 100% feasible and found the optimum. That
reproduces COMET's central finding.

But repairing the penalty encoding's output, one greedy add or drop, also
reaches the optimum. So the XY mixer's advantage over a *practitioner's*
penalty pipeline is zero here, which matches the warning in the Ising-machine
benchmarking literature that cheap feasibility repair washes out the
difference between constraint encodings.

And the penalised annealer, which anneals single-flip moves against a penalty
of 23, lands nowhere near the optimum while the constrained annealer, which
swaps one selected guide for one unselected one and so never leaves the
feasible set, finds it every time. An earlier version of this repo shipped
only the penalised annealer, which made QAOA look good by comparison. That was
a measurement artifact of a bad baseline.

### How hard are these instances? Not very

Reporting solver results without reporting instance hardness is how this field
produces meaningless benchmarks. Greedy's rank among all feasible sets, on
instances drawn from the real candidate pool, 20 instances each:

| collision weight | greedy optimal | mean rank | worst rank |
|---|---|---|---|
| 1 | 19/20 | 1.1 | 2 of 1001 |
| 4 | 19/20 | 1.1 | 3 of 1001 |
| 16 | 17/20 | 1.7 | 8 of 1001 |

Greedy is optimal most of the time and never far off. There is no room for a
quantum advantage at this scale because there is barely room for any
optimizer. `qcrispr solve` prints this hardness line before the solver table
and says so explicitly when greedy is already optimal.

## Measured data: a model beats published CFD by 3.5x

The synthetic genome above is for testing the search. This section uses real
cleavage measurements.

CHANGE-seq, via `OrensteinLab/SysEvalOffTarget`: 3,567,646 candidate sites
enumerated at up to six mismatches, joined against 202,043 measured sites
across 110 guides. At the standard reads>100 activity threshold that gives
67,637 active sites, an imbalance of 1:52. The published construction reports
67,476, so the join reproduces it to within 161 sites out of 67,000.

Protocol: leave-11-guides-out, ten folds, metrics computed per guide and
reported as a distribution. 109 of 110 guides have at least one active site
and so are evaluable.

| | mean AUPR | median | p10 | p90 | mean Spearman |
|---|---|---|---|---|---|
| published CFD | 0.1855 | 0.1565 | 0.0947 | 0.2894 | 0.1792 |
| gradient boosting, 24 features | 0.4352 | 0.4321 | 0.2909 | 0.5771 | 0.2047 |
| **+ per-position mismatch identity** | **0.4715** | 0.4637 | 0.3046 | 0.6866 | 0.2024 |

This comparison is the one the field does not have. The largest independent
deep-learning benchmark on this data, Zhang et al. 2023 in *Briefings in
Bioinformatics*, omits CFD entirely, and the papers that do include it report
only that it loses. On identical folds, CFD reaches 0.19 and a gradient-boosted
model on the same alignment information reaches 0.48, two and a half times
better.

Adding per-position mismatch identity was worth +0.036 mean AUPR, and most of
it landed in the upper tail: p90 moved from 0.577 to 0.687 while the median
moved only 0.032. The model got better at the guides it was already handling
well rather than at the hard ones. Those twenty columns are categorical codes
(0 for a match, 1-12 for which mismatch pair), which is the compact form of
the sequence encoding the stronger published models use: as a one-hot it
would be 240 columns and 3.4 GB, as categoricals it is 20 columns and the
histogram booster splits on them natively. `--basic-features` reproduces the
24-feature row.

Still short of the published state of the art. Yaish, Asif and Orenstein
report average AUPR 0.643 on this dataset. The remaining gap is
representational: their model reads the full sequence context, while these
features summarise an alignment. Closing it needs a sequence model, not more
boosting rounds.

Note what the Spearman column does *not* do. It barely moves between the three
rows, while AUPR more than doubles. Ranking which sites are active and
predicting how active they are come apart here, so reporting only one of them
would hide half the behaviour.

### 10,202 measured sites cannot be scored at all

Five percent of the measured sites have no candidate row. The candidate file
was enumerated mismatch-only, so a site whose alignment needs an insertion or
deletion has nothing to attach to at any mismatch threshold. The loader
reports the count rather than dropping them quietly.

That is the same blind spot the bulge section demonstrates on planted sites,
measured here on real cleavage data. The measured table writes the alignment
in directly, which makes these sites recoverable: a 23nt sequence containing
`-` marks a position where the DNA has no base, and a 24nt sequence carries
one extra DNA base.

`qcrispr bulges` pulls them out and scores them: 10,352 sites, 7,353 RNA
bulges and 2,999 DNA bulges, with 163 malformed spreadsheet rows skipped.

| subset | n | CFD-style rho | mismatch-count rho | median reads |
|---|---|---|---|---|
| all | 10,350 | **0.2248** | 0.1655 | 34 |
| RNA bulge | 7,351 | 0.2044 | 0.1586 | 32 |
| DNA bulge | 2,999 | 0.2774 | 0.1855 | 40 |

Scoring the aligned mismatch positions beats counting mismatches by about a
third in rank correlation, and DNA bulges rank better than RNA bulges. Both
numbers are low in absolute terms, which is the expected state of this
subproblem.

These are rank correlations against measured reads, **not** AUPR, and they are
not comparable to the ~0.045 AUPR that bulge-capable classifiers report. The
reason is structural: there are no paired negatives to compute AUPR against,
because standard enumeration cannot generate bulge-containing candidates in
the first place. Producing a negative set means bulge-aware enumeration across
the genome, which `offtarget.py` can do and this evaluation has not yet done.

## The published benchmark: refined TrueOT

The evaluation above is within-assay. This one is the protocol the field
treats as honest: train on a biochemical assay, test on a cellular,
individually validated benchmark, because in-vitro and in-cell readouts are
different distributions.

Training set: the bulge-containing CHANGE-seq table from
`OrensteinLab/CRISPR-Bulge`, 4,936,278 aligned sites of which 1,749,342 carry
a bulge. Benchmark: refined TrueOT, 354,352 sites, 100 active, 27 of those
with bulges, which matches the published composition exactly.

### A 60% leakage problem, found by checking

Six of the ten refined-TrueOT guides also appear in the CHANGE-seq training
file, and all six appear in the cellular GUIDE-seq file too. Training on
either unmodified scores the model partly on guides it has already seen.
Guide exclusion is therefore the default, and `--keep-overlap` reproduces the
leaked numbers so the effect is measured rather than assumed:

| configuration | all sites | bulge only | mismatch only |
|---|---|---|---|
| leaked, no transfer | 0.2044 | 0.1314 | 0.2379 |
| clean, no transfer | 0.2883 | 0.1876 | 0.3281 |
| leaked, with transfer | 0.5046 | 0.2811 | 0.5809 |
| clean, with transfer | **0.4273** | **0.2445** | **0.4989** |

The two leaked rows point in opposite directions, and that is the useful part.
Without the cellular stage, keeping the shared guides makes the model worse,
0.2044 against 0.2883. With it, they inflate the headline to 0.5046 against
0.4273, a paired difference of +0.0773 [+0.0002, +0.1638] on identical test
rows. The lower bound is two ten-thousandths above zero, so this clears the
bar and barely.

That asymmetry has a mechanism. The benchmark is cellular. Cellular rows for a
benchmark guide are close to test data, so letting them into the fine-tuning
stage lets the model memorise the very guides it will be scored on.
Biochemical rows for the same guide are a different readout and carry no such
shortcut, which is why the no-transfer leak does nothing useful.

So the 0.077 that exclusion gives up is larger than any improvement found
anywhere else in this repository. Reporting the leaked configuration would
have been the single most effective way to inflate this work, which is the
reason exclusion is the default rather than a flag.

### Which cellular data survives that exclusion

The archive carries six cellular assays, not one. Running the same guide check
over all of them, with `scripts/leakage_audit.py`:

| dataset | guides | shared with benchmark | rows | rows excluded |
|---|---|---|---|---|
| FullGUIDEseq, Lazzarotto 2020 | 78 | 6 | 3,271,049 | 236,583 |
| GUIDEseq, Lazzarotto 2020 | 58 | 6 | 2,120,340 | 236,583 |
| NewGUIDEseq, Lazzarotto 2020 | 20 | 0 | 1,150,709 | 0 |
| Tsai 2015 | 10 | 0 | 1,935,209 | 0 |
| Chen 2017 | 6 | 0 | 1,741,648 | 0 |
| Listgarten 2018 | 23 | 0 | 579,095 | 0 |

The leak is confined to the Lazzarotto panels. Tsai 2015, Chen 2017 and
Listgarten 2018 share no guide with the benchmark, so every row they contribute
is usable without weakening the held-out claim.

Pooling all six takes the fine-tuning set from 78 guides to 114, of which 108
survive exclusion. Four of the ten benchmark guides appear in no cellular file
at all, and no quantity of training data reaches those.

### Transfer learning is the whole gap

Training on a biochemical assay and testing on a cellular one asks the model
to cross a distribution shift. The fix is the one the published work uses:
train on CHANGE-seq, then fine-tune on cellular data, here by feeding the
biochemical model's score to a second model trained on the cellular rows. All
ten benchmark guides are excluded from every source.

That single change moved the full benchmark from 0.2883 to 0.4273, which
dwarfs every feature-engineering gain in this repo. The within-assay advantage
really does not survive the assay shift, and no amount of better features
substitutes for training on the readout you will be scored on.

Pooling all six cellular assays instead of one is the obvious next move, and
it does not work. Deduplicated correctly, the pool is 1,594,471 rows across
108 guides against 903,340 rows across 72, with the same 2,467 active sites,
and the benchmark goes from 0.4273 to 0.4547.

### Did pooling help? A paired bootstrap says no

Two models, two intervals, [0.343, 0.523] and [0.361, 0.557]. They overlap
almost entirely, and that overlap is not the test. Both models scored the same
351,483 sites, so the sites can be resampled once per replicate and both
models rescored on that resample. Their shared sampling noise cancels in the
difference, and the interval on the difference is much narrower than either
model's own:

| subset | one assay | six pooled | paired difference | replicates favouring the pool |
|---|---|---|---|---|
| all | 0.4273 | 0.4547 | +0.0274 [-0.0250, +0.0812] | 82.4% |
| bulge only | 0.2445 | 0.2171 | -0.0274 [-0.1380, +0.0713] | 29.6% |
| mismatch only | 0.4989 | 0.5422 | +0.0433 [-0.0295, +0.1166] | 89.4% |

Every interval contains zero. Pooling is not established, and on bulge sites
the point estimate moves the wrong way. Reproduce it with `qcrispr compare`,
which takes the two saved prediction files and needs no retraining.

### How this nearly became a false claim

An earlier version of this pooling code reported 0.5008 and a paired
difference of +0.0734 [+0.0129, +0.1335], clearing zero at 99.0%. That number
was an artifact of two bugs in the deduplication, and the sequence is worth
recording because the statistics did not catch either one.

The first was the key. A row is a guide, a genomic position and an alignment.
Keying on the alignment alone looks reasonable and is badly wrong, because a
23nt sequence recurs across the genome: in FullGUIDEseq 115,230 sequence keys
cover 775,499 rows at entirely distinct positions, and merging them deletes
real sites. Keying on position alone is also wrong, since one position can be
aligned to the guide in several ways and 266,402 rows of that file share a
position while describing a different alignment. The full key collides zero
times inside either file tested and still finds all 2,120,340 GUIDEseq rows
inside FullGUIDEseq. The wrong key was caught by re-running the published
single-assay number and getting 0.3958 instead of 0.4273.

The second was ordering. Negative subsampling ran before the duplicate check,
independently per file, so a site listed in k files entered with probability
1-(1-rate)^k instead of rate. That inflated the pooled negative set to
2,518,636 rows and skewed it towards sites several groups happened to report.
Fixing the order dropped the pool to 1,594,471 rows and the result to 0.4547,
at which point the paired difference stopped clearing zero.

So the apparent gain came from a biased negative set, not from the extra
assays. The paired bootstrap was working correctly throughout; it was
answering a question about two models, one of which had been trained on
quietly corrupted data. A narrow interval is not a defence against a bug
upstream of it.

### The stage-one feature was scoring its own training guides

Stage two takes stage one's score as an input feature. Stage one trains on
CHANGE-seq, stage two on cellular GUIDE-seq, and those two files share guides:
all 72 of them, once the benchmark guides are excluded. So the feature stage
two was fitting against was an in-sample prediction, more reliable during
fitting than it can be on the benchmark, where every guide is unseen. Stage two
learned to trust it accordingly.

This is stacking leakage, not test-set leakage. Benchmark guides are held out
of both sources throughout, so no reported number was inflated by it. An
optimistic feature during training is expected to cost accuracy rather than add
it, which is what makes the direction of the fix a prediction worth checking.

`--crossfit 4` refits stage one four times, holding out each fold of cellular
guides, and scores each fold's rows only with the model that never saw them.
Rows whose guide stage one never saw keep the full model's score, since they
were already out-of-sample.

| subset | in-sample feature | cross-fitted | paired difference | replicates favouring cross-fit |
|---|---|---|---|---|
| all | 0.4273 | 0.4597 | +0.0324 [-0.0150, +0.0765] | 91.0% |
| bulge only | 0.2445 | 0.1787 | -0.0657 [-0.1445, +0.0110] | 5.2% |
| mismatch only | 0.4989 | **0.5743** | **+0.0754 [+0.0226, +0.1345]** | 99.6% |

On mismatch-only sites the difference clears zero at 99.6%, and it is the
only effect here that still clears zero once corrected for the eight
configurations tried, which the section on selection sets out. The direction
matched the prediction made before the run, which is weak evidence that the
mechanism is the one described.

Bulge sites move the other way, and by enough to notice: 95.2% of replicates
prefer the leaky feature there.

My first explanation for that was fold noise. Bulge rows are a minority of
each guide's sites, so a stage-one model refitted without a fold of guides
should produce a noisier score for them, and a noisy feature is worse than an
optimistic one. That predicts the bulge harm shrinks as folds fall, since
fewer folds hold out more guides per refit. Running the sweep refuted it:

| folds | guides held out per refit | all sites | bulge only | mismatch only |
|---|---|---|---|---|
| 0 | none, in-sample | 0.4273 | 0.2445 | 0.4989 |
| 2 | 36 of 72 | +0.0157 | -0.0444 | +0.0578 |
| 4 | 18 of 72 | +0.0324 | -0.0657 | **+0.0754** |
| 8 | 9 of 72 | **+0.0369** | **-0.0533** | **+0.0624** |

Bold differences have paired intervals excluding zero.

The bulge harm did shrink at two folds, but so did the mismatch gain, so the
effects scale together rather than trading off. On the full benchmark the
difference rises monotonically with fold count, and at eight folds the
all-sites gain clears zero at 95%, though not once corrected for selection.
The
two subset columns peak at four folds and fall back at eight, which against
intervals of roughly +-0.05 is flat rather than a trend. Reading a peak into
+0.0754 against +0.0624 would be reading noise.

More folds means each refit trains on more guides, so its out-of-fold score
is a closer stand-in for a genuinely unseen guide. That fits the monotone
all-sites trend. It is an explanation for one column out of three and it does
not account for the bulge direction at all.

That pattern says the in-sample feature was genuinely helping bulge
prediction. Stage two was exploiting stage one's memory of specific guides,
and for bulge sites that memory transferred to the benchmark while for
mismatch sites it did not. Why bulges in particular is not settled here. With
27 active bulge sites and an interval spanning 0.25, the honest position is
that the bulge column cannot carry a mechanism.

Because the two subsets pull in opposite directions, the all-sites difference
does not clear zero, and `--crossfit` is therefore off by default.

### The metric itself was wrong on ties

AUPR is computed here rather than imported, on the argument that the metric
deserves auditing when the whole claim rests on it. That argument cuts both
ways: the implementation stepped once per row, which breaks ties in whatever
order they arrived and credits a positive for beating negatives it only drew
with. On a vector where every score is identical it returned 0.5 where the
only honest answer is the base rate.

Ties are not a corner case here. CFD is a product of discrete table lookups,
and the trained models put two thirds of all sites on a single value, rising
to 86% with cross-fitting. The correct computation steps once per distinct
score, and it moves the published baseline more than it moves the model:

| | before | after |
|---|---|---|
| CFD, all sites | 0.1446 | 0.1206 |
| CFD, per-guide mean | 0.1917 | 0.1855 |
| this model, all sites | 0.4274 | 0.4273 |
| this model, per-guide mean | 0.4756 | 0.4715 |

So the error was inflating the thing being beaten. Every conclusion in this
file survived the fix, and the CFD comparison is better than it was claimed to
be.

There was a test asserting agreement with sklearn, and it passed the whole
time. It drew scores from `rng.random`, which essentially never ties, so it
exercised everything except the broken path. The replacement tests round
scores to one decimal so a few hundred rows share ten values, and check the
degenerate cases directly. `qcrispr rescore` recomputes any benchmark table
from its saved predictions, which is how ten tables were corrected without
retraining.

Numbers quoted in the section above on the pooling near-miss are what was
reported at the time, under the old metric, and are left as they were said.

### What the intervals establish, and what they do not

AUPR with 95% percentile bootstrap intervals, 500 resamples:

Two configurations, because cross-fitting helps one subset and harms another.

| subset | n | active | CFD | no cross-fit | 8 folds | prior tools | Yaish & Orenstein |
|---|---|---|---|---|---|---|---|
| all | 351,483 | 100 | 0.1206 [0.062, 0.191] | 0.4273 [0.343, 0.523] | **0.4642 [0.375, 0.554]** | <=0.237 | 0.535 |
| bulge only | 118,170 | 27 | 0.0291 [0.013, 0.085] | **0.2445 [0.116, 0.436]** | 0.1912 [0.081, 0.349] | <=0.045 | >=0.213 |
| mismatch only | 233,313 | 73 | 0.2334 [0.150, 0.332] | 0.4989 [0.400, 0.602] | **0.5613 [0.455, 0.666]** | - | - |

Established:

* It beats every prior published tool on this benchmark. The lower bound,
  0.375 with cross-fitting and 0.343 without, sits above the <=0.237 ceiling
  reported for COSMID, CRISTA, CRISPR-Net and CRISPR-IP.
* On bulge sites it beats prior tools by a wide margin: lower bound 0.116
  against their <=0.045 ceiling.
* It beats CFD on every subset, with non-overlapping intervals on the full
  benchmark.
* Cross-fitting the stage-one feature improves mismatch-only prediction, at
  four folds and at eight independently, and survives correction for the
  eight configurations tried. Its effect on the full benchmark and on bulge
  sites does not survive that correction.

Not established:

* Parity with the 0.535 state of the art, in either direction. With
  cross-fitting the interval runs to 0.554, so it contains 0.535: this
  neither reaches that mark nor is distinguishable from it. An earlier
  version of this file claimed the upper bound fell just short of parity,
  which was true of the configuration measured then and is not true now.
* Beating the specialist bulge model. The point estimate of 0.2445 is above
  its >=0.213, but with 27 positives the interval runs to 0.436 and contains
  it. A point estimate above a published number is not a win when the
  interval is this wide.

That last distinction is the reason the intervals are here at all. With 100
positives it would have been easy to report 0.2445 against 0.213 as a victory.

Caveats attached to every number above: training keeps 30% of negatives to
make 4.9M rows tractable, which shifts the class balance the model sees but
not the ranking it is scored on, since the benchmark is never subsampled.
2,869 benchmark rows (0.81%) failed alignment parsing and were dropped, none
of them active, so no positive was lost. Predictions are saved to
`results/trueot_predictions.npz` so the metric can be re-analysed without
retraining.

## Best configuration, measured on data that decided nothing

Clean fold, 641,281 rows, 376 positives, stage-one leak fixed, no selection or
early stopping or thresholding taken on these guides.

| configuration | AUPR | bulge | mismatch |
|---|---|---|---|
| trees | 0.5077 [0.4592, 0.5563] | 0.2199 | 0.5606 |
| CNN binary, 3 seeds | 0.5396 [0.4942, 0.5867] | 0.3617 | 0.5756 |
| CNN graded, 3 seeds | 0.5529 [0.5070, 0.6004] | 0.3739 | 0.5896 |
| trees + binary | 0.5648 [0.5211, 0.6127] | 0.3527 | 0.6047 |
| **trees + graded** | **0.5714 [0.5269, 0.6192]** | 0.3480 | 0.6136 |
| all three | 0.5683 [0.5242, 0.6156] | 0.3778 | 0.6070 |

Paired against the best alternatives, Bonferroni over the six comparisons made
on this fold:

| comparison | difference | verdict |
|---|---|---|
| trees+graded vs trees | +0.0637 [+0.0292, +0.0995] | established |
| trees+graded vs CNN binary | +0.0318 [+0.0028, +0.0592] | established |
| trees+graded vs CNN graded alone | +0.0185 [-0.0079, +0.0441] | contains zero |
| trees+graded vs trees+binary | +0.0066 [-0.0073, +0.0195] | contains zero |

So the ensemble is established over the trees and over binary-trained CNNs. It
is NOT established over a graded CNN on its own, nor over the binary ensemble.
The honest recommendation is trees + graded CNN, with the caveat that the last
two increments are not separable at this sample size.

### What graded supervision actually does: it reduces variance

Per seed, on the same fold:

| | seeds | mean | sd |
|---|---|---|---|
| binary ranking | 0.4525, 0.5250, 0.5823 | 0.5199 | 0.0651 |
| graded reads | 0.5178, 0.5355, 0.5384 | 0.5305 | **0.0111** |

The means differ by 0.011. The standard deviations differ by a factor of six.
Graded supervision is not finding a better optimum, it is finding the same one
reliably, which is what 789,396 positive-positive orderings buy over 1,257
binary labels: a much better conditioned objective.

That also corrects an earlier number in this file. A single-seed comparison put
graded ahead by +0.0653, but seed 0 of the binary runs was the unlucky 0.4525,
so most of that gap was initialisation rather than supervision.

### Why averaging pays

| pair | spearman |
|---|---|
| trees vs CNN binary | +0.0400 |
| trees vs CNN graded | +0.0733 |
| CNN binary vs CNN graded | +0.7158 |

The trees and either CNN are close to independent, so averaging them reduces
variance substantially. The two CNN variants correlate at 0.72, so graded
training contributes stability rather than diversity. The two gains have
different sources, which is why they partly compose.

## Reinstated: the two-model ensemble, established on uncontaminated data

The ensemble recommendation was withdrawn earlier in this file on the strength
of a comparison against a CNN whose stage one had trained on the evaluation
guides. With that leak fixed the verdict reverses, and the reversal is the
clearest result this project has.

Clean fold, 376 positives, no decision of any kind taken on these guides:

| model | AUPR | bulge | mismatch |
|---|---|---|---|
| trees | 0.5077 [0.4592, 0.5563] | 0.2199 | 0.5606 |
| sequence CNN, 3 seeds | 0.5396 [0.4942, 0.5867] | 0.3617 | 0.5756 |
| **equal-weight ensemble** | **0.5648 [0.5211, 0.6127]** | 0.3527 | 0.6047 |

| paired comparison | difference, 98.33% | replicates favouring |
|---|---|---|
| ensemble vs trees | **+0.0572 [+0.0264, +0.0894]** | 100.0% |
| ensemble vs CNN 3-seed | **+0.0252 [+0.0036, +0.0478]** | 99.8% |

Both clear zero at the Bonferroni level for the three comparisons made on this
fold. It is the only result here established over BOTH of its components on
data that decided nothing.

Measured Spearman between the two models is +0.0400, essentially independent,
which is why equal weighting pays. It also fits the weighting theory: equal
weights are optimal when component qualities match, and 0.5077 against 0.5396
matches in a way 0.5077 against the leaked 0.6548 did not.

That is the substantive point about the leak. Before the fix this same
comparison read -0.0203 with 6.5% of replicates favouring the ensemble, and the
recommendation was withdrawn. Inflating one component to 0.6548 made averaging
look like dilution. The leak did not merely move a number, it inverted a
conclusion, which is why the ordering fix below matters more than the retracted
figure it produced.

## Withdrawn: the sequence model is not established as better

The section below reported the CNN beating the trees by +0.1329 on a fold where
nothing was selected. That number was wrong, and the cause was a leak in this
repository's own code.

`cmd_deep` loaded the biochemical pretraining corpus BEFORE computing the guide
split, so excluding held-out guides from stage one was structurally impossible;
it excluded only the ten benchmark guides. `cmd_select` loads cellular data
first, splits, then loads biochemical, so the trees were protected and the CNN
was not. Since 78 of the 114 cellular guides also appear in CHANGE-seq, the
CNN's stage one trained on the very guides it was then scored on.

Corrected, with stage one excluding 64 guides (10 benchmark plus 54 held out):

| | clean fold, matched, 376 positives |
|---|---|
| trees | 0.5077 |
| CNN seed 0 | 0.4525 |
| CNN seed 1 | 0.5250 |
| CNN seed 2 | 0.5823 |
| CNN mean | 0.5199, sd 0.0651 |
| CNN with the leak, seed 0 | 0.6548 |

The leak was worth +0.2023 on seed 0, larger than every intervention measured
in this project and larger than the gap to the published state of the art.
Corrected, the seed-mean difference is +0.0123, t = 0.33 on 2 df, p = 0.77, and
the 3-seed paired difference is +0.0319 [-0.0057, +0.0685], containing zero.
One of the three seeds is worse than the trees.

So there is no established difference between the sequence model and the
trees.

### How far the leak reached, measured rather than guessed

The commit that introduced this withdrawal said several intervention verdicts
were now untestable. That was an overstatement and is corrected here.

`cmd_deep` always passed the ten benchmark guides to the biochemical load, so
for evaluation ON THE BENCHMARK stage one never saw the test guides. Benchmark
numbers are therefore uncontaminated. The leak reached only evaluations on the
cellular clean fold, whose 54 held-out guides were not excluded and of which 78
of 114 cellular guides appear in CHANGE-seq.

Unaffected, and still standing: every intervention verdict measured on the
benchmark. Joint multi-assay training 0.3084, CrisprNet at full strength
0.3984, CrisprNet importance-weighted 0.2868, graded reads 0.4924, the additive
family 0.3342, trees 0.4642, 3-seed CNN 0.5006.

Affected, and limited to three comparisons: CNN versus trees on the clean fold,
withdrawn and redone above; graded versus binary supervision, where both runs
carried the same leak so the difference is probably preserved but is
unverified; and the ensemble against the CNN, whose CNN side was contaminated.

Two lessons worth more than the retracted number. `scripts/leakage_audit.py`
could never have found this, because it intersects cellular guides against the
benchmark and never against the pretraining corpus. And the fix is an ordering
constraint, not a line of logic: the training corpus cannot be loaded before
the evaluation split is known, or excluding the held-out guides from it is
impossible to express.

## Superseded: the first clean-fold comparison

Everything in this section was measured before the stage-one leak was found.
Its +0.1472 figure is withdrawn; see the sections above for the corrected
numbers. It is kept because the reasoning was sound given what was known, and
because the failure was in the code rather than the analysis.

Every number above is measured on a set that was used for some choice. The
benchmark has been read many times and configurations were picked by it. The
cellular validation split chose the training step and the cross-fit setting.
So both pipelines now hold out a third fold of guides: excluded from stage one
and stage two, with no early stopping, no configuration choice and no
threshold taken on it. 376 positives.

| model | all | bulge only | mismatch only |
|---|---|---|---|
| trees | 0.5077 [0.4592, 0.5563] | 0.2199 | 0.5606 |
| **sequence CNN** | **0.6548 [0.6112, 0.6962]** | 0.4875 | 0.6859 |
| equal-weight ensemble | 0.6346 [0.5886, 0.6767] | 0.4415 | 0.6695 |

| comparison | difference, 98.33% | replicates favouring |
|---|---|---|
| CNN vs trees | +0.1472 [+0.0955, +0.1985] | 100.0% |
| ensemble vs CNN | -0.0203 [-0.0514, +0.0108] | 6.5% |
| discriminant-weighted vs CNN | -0.0148 [-0.0447, +0.0145] | 11.2% |

Those intervals resample rows and nothing else. They omit training-seed
variance entirely, so around a single-seed score they understate the real
uncertainty. Three model seeds on the identical fold, with the split seed held
fixed so only initialisation varies:

| | clean-fold AUPR |
|---|---|
| trees (deterministic) | 0.5077 |
| CNN, model seed 0 | 0.6548 |
| CNN, model seed 1 | 0.6695 |
| CNN, model seed 2 | 0.5974 |
| CNN mean | 0.6406, sd 0.0381 |

Seed-mean difference +0.1329, se 0.0220, t = 6.04 on 2 df, p = 0.0263, with a
95% interval of [+0.0382, +0.2275] that does include seed variance. Significant
at 95%, not at the Bonferroni level for three comparisons, which needs
t > 7.649. Every one of the three seeds beats the trees, the worst by +0.0897,
which needs no distributional assumption at all.

So the sequence model does beat the trees, by about 0.13 rather than the 0.147
a single lucky seed showed. It is the only model comparison here measured on
data that decided nothing.

Ensembling does not help here, and weighting by relative discriminant does not
rescue it. Neither loss clears zero, so neither is established, but both point
the same way.

### Two retractions that were themselves wrong

Worth recording because the failure mode is subtle and cost several hours.

Reading AUPR out of a training log and comparing it against a number computed
on matched rows is not a comparison. The `deep` command logs AUPR over its own
clean fold, 2,416,653 rows; the trees see the 641,281 of those that
`parse_alignment` accepts. Fewer negatives, higher AP. Seed 1 reads 0.5340 in
the log and 0.6695 on matched rows.

That happened twice. First the three "seeds" turned out to be three different
folds, because one `--seed` controlled both the split and the model
initialisation; `--split-seed` is now separate. Then the fixed-fold numbers
were read from logs again and appeared to show seed variance of 0.0977, when
on matched rows it is 0.0381.

The row-key join exists to prevent exactly this and was bypassed both times by
grepping a log instead. The join is cheap and asserts on mismatch. A log line
is convenient and silently measures something else.

### Why the benchmark and the clean fold disagree about ensembling

On the benchmark the ensemble gained: 0.5360 against 0.5006 for the CNN. On
the clean fold it lost: 0.6346 against 0.6548. That is not a contradiction once
the weighting theory is applied.

For two rankers with correlation rho and class separations mu_1, mu_2 on a
probit scale, the variance-minimising weight is proportional to the Fisher
direction, and equal weighting is optimal only when mu_1 = mu_2. On the
benchmark the two models are close, 0.4642 and 0.5006, so equal weight sits
near the optimum. On the clean fold they are far apart, 0.5077 and 0.6548, so
equal weight over-weights the weaker component and dilutes.

Measured Spearman between the two on the clean fold is +0.0063, essentially
independent, which makes the optimal weight close to proportional to
discriminant and the equal-weight penalty largest.

So whether to ensemble is not a fixed property of these two models. It depends
on their relative quality on the distribution being scored, and that differs
between the cellular folds and the benchmark. The defensible recommendation is
the sequence model alone, with the ensemble reported as measured rather than
recommended.

## Thirteen configurations, one hundred positives

Every result above was measured against the same refined TrueOT benchmark,
which has 100 active sites. Over this project's history thirteen configurations
were run against it: pooled cellular assays, all cellular negatives,
cross-fitting at two, four and eight folds, log loss, log loss with
cross-fitting, and two leaked variants. The best was then written into the
abstract.

A 95% interval read after that choice is not a 95% interval. It ignores that
the reported number is the maximum of eight draws. `qcrispr compare --alpha`
computes the Bonferroni level for the six interventions that were candidates
for improving the model, 0.05/6, which is a 99.17% interval, with 4,000
resamples because the tails of a 99% interval cannot be resolved from 500.

| intervention | all sites | mismatch only |
|---|---|---|
| six assays pooled | +0.0274 [-0.0420, +0.1015] | +0.0433 [-0.0442, +0.1432] |
| all cellular negatives | +0.0299 [-0.0318, +0.1011] | +0.0454 [-0.0286, +0.1247] |
| cross-fit, 2 folds | +0.0157 [-0.0572, +0.0967] | +0.0578 [-0.0171, +0.1441] |
| cross-fit, 4 folds | +0.0324 [-0.0309, +0.1001] | **+0.0754 [+0.0008, +0.1596]** |
| cross-fit, 8 folds | +0.0369 [-0.0128, +0.0934] | **+0.0624 [+0.0051, +0.1293]** |
| log loss | **-0.1187 [-0.2068, -0.0306]** | **-0.1104 [-0.2163, -0.0123]** |

What survives the correction:

* Cross-fitting improves mismatch-only prediction. Four folds and eight folds
  both clear zero independently, which is more convincing than either alone.
* Log loss is worse than squared error, on the full benchmark and on mismatch
  sites.

What does not, including two claims this repository previously called
established:

* Cross-fitting improves the full benchmark. At 95% this read +0.0369
  [+0.0020, +0.0718]; corrected it is [-0.0128, +0.0934]. The commit that
  introduced it called it the only established gain here, which was true of a
  single comparison read in isolation and is not true of the comparison that
  was actually made.
* Cross-fitting harms bulge sites. At 95% this read -0.0533 [-0.1423,
  -0.0015]; corrected it is [-0.1765, +0.0219].
* Pooling cellular assays, and keeping every cellular negative.

Bonferroni does not repair this, it only bounds it. The correction accounts
for how many times the benchmark was looked at, not for the fact that each
look informed the next thing tried, which is the stronger form of the same
problem and has no post-hoc fix. The benchmark has been used for model
selection and is no longer a clean held-out set for this project.

The right protocol was available the whole time and was not used: choose the
configuration on the CHANGE-seq cross-validation already in this repository,
then run the chosen one against TrueOT once. One test needs no correction.
Anyone continuing this work should do that rather than adding a ninth
configuration, and should treat the numbers above as the ceiling of what this
benchmark can still support rather than as a scoreboard.

## Head to head against the published model

Every comparison in the sections above is a number from this project set beside
a number printed in Yaish and Orenstein's paper. That is weaker than it looks.
Two figures can differ because the models differ, because the metric
implementations differ, or because the row sets differ. This project has
already produced three wrong conclusions from exactly that confusion.

Their trained weights are in their repository, so the comparison is runnable.
It has now been run, and it corrected two errors in this file.

### The first error: comparing against the wrong model

This file claimed 0.535 as the figure held by "the transfer-learning model that
defines the state of the art". Their paper does not report one model. It reports
four, in a single sentence, on the full refined TrueOT set:

```
TL-GRU-Reg 0.535,  TL-GRU-Emb-Reg 0.527,  TL-GRU-Class 0.522,  TL-GRU-Emb-Class 0.498
```

Their repository maps the architecture names: `c_2` is GRU-Embd and `c_3` is
GRU, with `continue_from_change_seq` marking the transfer-learning setting. So
0.535 is `regression/c_3`, and the model this project was implicitly compared
with for most of its life was a regression head on a non-embedding GRU that had
never been run here.

All four variants ship as weights, five ensemble members each, under
`files/bulges/1_folds/5_revision_ensemble_{0..4}_exclude_RHAMPseq_continue_from_change_seq/`.
Running all four on the benchmark gives:

```
model                                 measured   paper   mismatch   bulge
TL-GRU-Class      (classification/c_3)  0.5380   0.522     0.6273  0.2956
TL-GRU-Reg        (regression/c_3)      0.5350   0.535     0.6266  0.2691
TL-GRU-Emb-Reg    (regression/c_2)      0.5270   0.527     0.6215  0.2443
TL-GRU-Emb-Class  (classification/c_2)  0.4976   0.498     0.5960  0.2451
```

Three of the four land on their published value to the paper's own rounding.
That is an exact reproduction and it confirms the name mapping.

The fourth does not. `classification/c_3` measures 0.5380 where the paper
reports 0.522. The gap is 0.016, well beyond rounding, and it is reported here
as measured rather than explained away. Since the other three match exactly,
the likeliest reading is that the released weights for that variant come from a
different run than the one the paper tabulates. It also means their best
released model scores 0.5380 rather than the 0.535 the paper highlights.

### The second error: the wrong metric for the design

The benchmark has 354,352 rows, 100 of them positive, and those 100 sit inside
10 sgRNAs. One sgRNA holds 33 of them:

```
GAAGGCTGAGATCCTGGAGGNGG   68003 rows   33 positives
GGACTGAGGGCCATGGACACNGG   41058 rows   13 positives
GTCCCTAGTGGCCCCACTGTNGG   19219 rows   10 positives
GCTGGTACACGGCAGGGTCANGG   25713 rows    9 positives
GTAACGGCAGACTTCTCCACNGG   16635 rows    9 positives
AACTGAGTCCCAAGGTGGGTNGG   32056 rows    8 positives
TGAGAAGCCTGGCTGAATTANGG   31669 rows    8 positives
GTCAGGGTTCTGGATATCTGNGG   36195 rows    7 positives
TGGTAATGATGGCTTCAACANGG   36184 rows    2 positives
GAGAATCAAAATCGGTGAATNGG   44751 rows    1 positives
```

Rows inside one sgRNA share a guide sequence, a cell type, an assay and a
validation campaign. They are not independent. Every interval in this file up
to now resampled rows, which counts 100 independent units where the design
provides 10.

For a cluster-correlated mean, Var = sigma^2 (1/N + (N-1) rho / N). That does
not fall to zero as N grows but to sigma^2 rho, so past a point more rows buy
nothing and the effective sample size sits nearer the number of clusters. The
honest interval resamples sgRNAs.

Doing so widens the paired intervals by 1.1 to 1.5 times. That is smaller than
expected before measuring it, and the prediction was that it would be much
worse. It does not change any verdict here, because none of them was close.

### Average precision: a dead heat

```
                       mine    theirs    row-level 95%          sgRNA-level 95%
TL-GRU-Class         0.5337    0.5380   -0.0032 [-.065,+.058]  -0.0065 [-.082,+.059]
TL-GRU-Reg           0.5337    0.5351   -0.0003 [-.056,+.057]  -0.0125 [-.091,+.074]
TL-GRU-Emb-Reg       0.5337    0.5270   +0.0086 [-.042,+.060]  +0.0028 [-.061,+.064]
TL-GRU-Emb-Class     0.5337    0.4977   +0.0357 [-.024,+.093]  +0.0348 [-.038,+.093]
```

Every interval contains zero under both models. This project's ensemble is
indistinguishable from all four published variants, with point estimates on
either side of them.

### What this benchmark can actually resolve

Running the same paired bootstrap among their own four variants settles how much
of this is a property of the benchmark rather than of any model. None of the six
pairs is resolvable. Median interval half-width is 0.0470, against a published
spread across the four of 0.037.

So the benchmark cannot separate a 0.037 difference, and the paper's own
four-way ordering is not established by it. Assuming the half-width scales with
one over the square root of the positive count, resolving 0.037 needs about 161
positives, roughly twice this benchmark. That is a modest target and worth
stating plainly: the shared out-of-sample benchmark in this field is one
validation campaign away from being able to rank its own models.

There is no larger set available for this comparison. The obvious move is to
use this project's clean cellular fold, which has 376 positives, but their
released models fine-tune on FullGUIDEseq, which is the file that fold is drawn
from. Their model trained on those guides. Refined TrueOT is the only set on
which both models are genuinely out of sample, and its resolution is therefore
the ceiling on any claim either side makes.

### Recall at depth, where the two families do differ

Average precision weights the very top of the ranking heavily. A lab validating
the top k candidate sites cares about something else: how many real off-targets
fall inside those k. The two questions come apart here.

Mean rank of the positives, where 1.0 is the top of the list:

```
mine                 0.99795
mine + their best    0.99817
TL-GRU-Emb-Class     0.99661
TL-GRU-Class         0.99569
TL-GRU-Emb-Reg       0.96062
TL-GRU-Reg           0.95201
```

Their two regression heads rank positives far lower on average and still reach
the same average precision, by placing a few positives extremely high while
leaving a tail of them deep in the list. Positives recovered in the top k:

```
model                 k=100  k=300  k=1000  k=3000  k=10000  k=30000
mine                     48     77      91      97       99       99
mine + their best        52     80      90      96       97      100
TL-GRU-Class             50     75      87      93       96       98
TL-GRU-Emb-Class         52     68      83      94       97       99
TL-GRU-Emb-Reg           50     76      89      92       94       94
TL-GRU-Reg               48     74      90      93       93       93
```

A Bonferroni correction over seven depths and four variants would need a 99.82%
interval, and a bootstrap over 10 clusters cannot estimate a tail that thin.
So the test is one pre-specified depth, k = 10000, Holm-corrected across the
four variants, with the grid reported descriptively beside it.

```
TL-GRU-Reg        +0.0599  p 0.0122  Holm alpha 0.0125   significant, barely
TL-GRU-Emb-Reg    +0.0521  p 0.0554  Holm alpha 0.0167   not significant
TL-GRU-Class      +0.0308  p 0.1501  Holm alpha 0.0250   not significant
TL-GRU-Emb-Class  +0.0215  p 0.2162  Holm alpha 0.0500   not significant
```

One of four clears correction, at p = 0.0122 against a threshold of 0.0125.
A 10-cluster bootstrap does not support a p-value to three decimals, so that
margin is inside the noise of the procedure and should not be called
established on its own.

The sign pattern across depths is the better evidence. Against both regression
heads this ensemble is favoured at six of seven depths and clears zero at every
cut from 3,000 rows down to 100,000. Against both classification heads it is
favoured at four of seven and clears zero only at 1,000 and 3,000. At k = 100,
the very top of the list, it is behind three of the four.

So the defensible statement is narrow. This ensemble recovers more real sites
at screening depth than their regression heads, including the variant whose
0.535 the paper highlights, and it matches their classification heads. Being
better at depth and slightly worse at the very top is the same trade-off the
mean-rank table shows, seen from the other side.

This metric was chosen after seeing the benchmark. That is selection, and the
grid is printed in full for that reason: the pattern holds across depths rather
than appearing at one flattering cut.

### Combining the two families

Spearman between this ensemble and their four variants is -0.4497, -0.2484,
+0.4291 and +0.4525. The negative figures are not an orientation bug. Inverting
their scores drops average precision to 0.00015, the base rate. Restricted to
the 100 positives all four correlate +0.84 to +0.88 with this ensemble. The
disagreement is entirely among the negatives, where their regression head packs
almost everything into a sliver around zero: median 0.0017, 99th percentile
0.0052, some values negative because the head predicts a log read count. The
ordering inside that sliver carries little information.

Models that agree about danger and disagree about noise should combine well,
and they do. Equal-weight rank averages, nothing fitted:

```
mine                   0.5337
their best             0.5380
their four pooled      0.5451
all eight components   0.5739
mine + their pool      0.5733
mine + their best      0.5801
```

Against this project's own ensemble, with Bonferroni over six comparisons and
sgRNA clustering, the combination clears zero: +0.0434 [+0.0039, +0.1041].
Against their best variant it does not: +0.0369 [-0.0253, +0.0944]. The reason
is arithmetic rather than interesting. The improvement is +0.042 and the
benchmark's resolution floor is 0.047.

The decision to try this came from a correlation measured on the same rows, so
it is test-set-informed even though the rule fits nothing. A clean version needs
a set where both model families are out of sample, which is the same thing the
resolution problem needs.

### Loading their model without executing it

Their `Model.load_model_instance` calls `pickle.load` on a file from a cloned
repository. This project forbids that in `scripts/import_cfd.py`, and the rule
does not get an exception for being convenient.

The pickles are small, 365 to 410 bytes. Disassembling the opcode stream with
`pickletools.genops` executes nothing and shows every global a pickle would
construct. Across all 20 files there are exactly three, all theirs:
`OT_deep_score_src.nn_models.C_2`, `.C_3` and
`OT_deep_score_src.general_utilities.Model_task`. No `os`, no `builtins`, no
`posix`, and no `INST`, `OBJ` or `EXT` opcodes anywhere.

Given that, loading with an unpickler whose `find_class` allowlists those three
names is safe, and that is what the runner does instead of calling their loader.
The HDF5 architecture is scanned for `Lambda` layers before Keras deserializes
it, because a Lambda layer can carry marshalled bytecode.

The object itself is a hyperparameter record, not weights: a 24-position window
over 25 symbol classes, embedding width 44, dropout 0.2, dense layers 128 and
64, Adam at 5e-4, batch 512. The 24-position window matches the one this
project's CNN arrived at independently.

### What it took to run their code in 2026

Five blockers, in the order they appeared. None is a fault in their work.

1. TensorFlow publishes no wheel for Python 3.14, so the environment is 3.9.6.
2. `tensorflow-macos` 2.15.1 installs as an empty shim whose RECORD has six
   entries. The real package is `tensorflow`, pinned below 2.16 so that Keras 2
   loads their `.h5` files.
3. xgboost and catboost need `libomp`, unavailable here. Both are stubbed with
   classes that raise on construction, so a silent substitution cannot affect a
   result. Their prediction path constructs neither.
4. `pkg_resources` is absent from modern environments.
5. setuptools 82 removed `pkg_resources` outright, so installing setuptools is
   not enough. The pin is `setuptools<81`.

Their prediction entry point imports the MOFF scoring model, xgboost and
catboost before it can score a row with a GRU, and then passes
`include_gmt_score=False` so MOFF is never used. That import chain is the only
reason any of the above matters.

### Joining the two prediction sets

Their output covers all 354,352 rows. This project's tree pipeline covers
351,483, because `parse_alignment` returns None on 2,869 of them. A positional
join across that gap is the error that invalidated three earlier comparisons
here, so the join is verified rather than assumed: the skip rule is replayed
over the benchmark in order to recover the kept rows as a subsequence, and the
recovered labels and bulge counts are checked elementwise against the arrays in
each stored prediction dump. A first attempt replayed the wrong rule, assuming
deduplication, and the check caught it by failing loudly on a shape mismatch.

### This project's own combination rule, recovered

The figure this file reported as 0.5334 was not reproducible from the stored
components, which score 0.5277. Neither `reproduce.sh` nor the CLI builds the
ensemble, so the published number came from a script that no longer exists.

Testing the plausible rules against the recorded value identifies it: a rank
mean over four components, the trees plus each of the three CNN seeds, scores
0.5337. The stored dump is a different and slightly worse artefact, correlating
+0.8575 with the real rule. The figure in this file is now 0.5337 with the rule
stated, and `results/head_to_head.txt` carries the full table.

### A faster bootstrap, and two wasted runs

Average precision steps once per distinct score, and resampling changes only how
often each row appears, never the scores. So the sort and the distinct-score
grouping can be computed once and each resample reduces to segment sums over
multiplicities. Top-k recall works the same way, with one `searchsorted` per
depth. Both kernels are exact, and both assert agreement with the direct
computation before any interval is reported.

This was learned twice. The first statistics run re-sorted 351,483 rows on
every one of 4,000 resamples across three concurrent jobs, and the first recall
run did 100,000 full sorts. Both were killed rather than left to finish.

### Where that leaves the claim

This is not a frontier model, and the measurement now says so rather than the
inference.

On average precision it is indistinguishable from all four published variants
on the only benchmark where both families are out of sample, and that benchmark
cannot resolve differences below about 0.05 in any case. Its own four-way
ranking does not survive its own resolution. At screening depth there is a real
and narrow advantage over their regression heads and parity with their
classification heads, on a metric chosen after seeing the data and significant
after correction in one of four comparisons by a margin inside the procedure's
noise. The strongest predictor measured anywhere here is the combination of both
families at 0.5801, which cannot be certified as better than theirs for the same
resolution reason.

The claim this work does support, which it did not set out to make, is about the
benchmark rather than the model. The field's shared evaluation cannot tell its
models apart, the uncertainty everyone reports is computed on rows when the
design provides ten clusters, and the figure most often quoted as the state of
the art belongs to the variant that is worst at the depth a screen actually
uses.


## What is not done

The selection experiments run on a synthetic genome, and that is deliberate
rather than pending. Set-level selection only has something to optimise when
candidate guides share off-target loci, so the generator in `sequence.py`
plants those collisions where a real 120kb window would give none. Those
instances test the encoding and the solvers. They say nothing about biology.
Every off-target number in this README comes from measured data: CHANGE-seq
for training, 110 guides and 202,043 measured sites at GEO `GSE149295`, and
refined TrueOT for testing.

The on-target score is a crude proxy, three design rules in a trig function,
not a trained model. `pip install rs3` gives Rule Set 3 and is maintained.

Bulge scoring in the hand-written model is a placeholder. CFD has no bulge
term and none exists, so `BULGE_PENALTY = 0.3` makes a bulge site cost
something rather than scoring as a perfect match. It is fitted to nothing. The
learned model does better, 0.2445 against 0.0293 for CFD on bulge-only sites,
but 27 active sites cannot separate that from the 0.213 of a model built for
bulges. Finding the sites is the part this repository settles.

The QAOA ceiling is 18 qubits of exact statevector, so candidates are
pre-filtered by a linear score before the quantum solver sees them. Any guide
dropped there is invisible no matter how good the optimisation is. The
classical solvers never need that filter.

No label here was measured in this lab. All of them come from published
assays, and a biochemical assay disagrees with a cellular one often enough
that the transfer stage exists to absorb the difference. The selection scores
remain unitless.

## Tests

```bash
pytest
```

They cover the strand-coordinate mapping, the bulge alignment in both
directions, the CFD convention and its refusal to fall back silently when a
real table is loaded, the QUBO energy convention, Dicke state preparation,
that the XY mixer conserves Hamming weight at any angle, that the swap
neighbourhood's incremental delta matches full recomputation, and that no
solver ever beats the exact optimum.

One test asserts the hand-written parameterisation is *worse* than published
CFD by a wide margin, so that silently failing to load the real table shows up
as a failure instead of as slightly different numbers.
