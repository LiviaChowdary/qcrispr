# The magnitude gap

## Why this replaces the detection target

The project spent its effort trying to beat a published ensemble at detection,
ranking which genomic sites get edited. That target turned out to be a poor
one. The margins are small, the held-out set carries 20 eligible guides, and a
+0.016 ranking edge cannot be established on it: the minimum detectable effect
at 80% power is roughly 0.033. An independent benchmark of 14 tools reached the
same place from the other direction and found that combining tools yields only
modest improvements.

Detection is also not the thing a gene-editing therapeutic programme needs
most. Off-target prediction exists for preclinical safety assessment, and a
safety package has to say how much editing happens at each site, not only
produce a ranked list of suspects. Kaufmann et al. 2026 (PMID 42503868) report
that across all 14 tools the correlation between predicted score and observed
indel frequency is "weak to moderate", and that recall reaches only about 77%
in the top 500 candidates.

That is an open problem with large headroom, and it is measurable.

## What was measured

`scripts/magnitude_eval.py`, run on the 70 contamination-free CRISPRoffT
guides, none of which appear in the CHANGE-seq, GUIDE-seq or New GUIDE-seq
panels the published models were trained on.

Units are not comparable across source studies. LAM-HTGTS reports values above
100, evidently junction counts rather than a percentage, and `Indel_accu%`
(treated minus control) carries 1,462 legitimately negative values. So
correlation is computed within each (guide, technology) group, where the unit
is necessarily consistent, and aggregated across groups with groups as the
clustering unit.

51 groups qualified, covering 4,019 sites, median group size 29.

| scorer | magnitude, Spearman rho | 95% CI | groups rho>0.5 |
|---|---|---|---|
| CFD | +0.251 | [+0.163, +0.338] | 9/51 |
| their 4-way ensemble | +0.404 | [+0.302, +0.507] | 26/51 |
| regression/c_2 | +0.405 | [+0.302, +0.508] | 26/51 |
| classification/c_2 | +0.405 | [+0.309, +0.502] | 25/51 |

Restricted to validated true sites only, 39 groups and 780 sites, the ensemble
falls to +0.380 and CFD to +0.252, while regression/c_2 leads at +0.399.

## The gap itself

On the same 43 groups where detection is scoreable:

| | detection (mean AP) | magnitude (mean rho) |
|---|---|---|
| CFD | 0.617 | +0.251 |
| their ensemble | 0.777 | +0.404 |

A model that finds off-target sites well reaches rho +0.40 at saying how much
editing occurs there, which is about 16% of the rank variance. Half the groups
sit below rho 0.5. For deciding whether a candidate therapeutic edits a
particular off-target site enough to matter, that is close to uninformative.

Headroom is +0.40 to 1.0, against +0.6763 to maybe +0.69 on the detection
target.

## Why this codebase is placed to work on it

The trainer already has a graded loss on log1p of reads, built for magnitude
rather than presence. The direction of the published results supports it: over
validated sites the regression heads beat the classification heads, +0.399
against +0.346.

## What is not established

- Only 839 of 1,073 validated positives carry a magnitude value, and 90.6% of
  all shortlist rows do.
- Cross-study unit inconsistency means this measures within-group RANKING of
  magnitude. Absolute calibration, the number a submission actually quotes, is
  not addressed and would need per-assay harmonization.
- 51 groups is better than 20 guides but still modest. Any improvement has to
  clear a cluster-robust interval on 51 units, not a pooled one on 4,019 sites.
- The qcrispr model has not been measured here at all. Its checkpoints were
  lost and it needs a retrain before it can be placed in these tables.
