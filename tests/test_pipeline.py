"""Tests for the scoring model, the QUBO encoding, and the three solvers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qcrispr.design import GuideCandidate
from qcrispr.offtarget import (
    GenomeIndex,
    LocusRegistry,
    OffTarget,
    burden,
    locus_keys,
)
from qcrispr.qubo import build_guide_qubo
from qcrispr.data import OffTargetDataset, parse_alignment
from qcrispr.evaluate import average_precision, guide_folds, spearman
from qcrispr.features import (
    BULGE_FEATURE_NAMES,
    FEATURE_NAMES,
    alignment_feature_names,
    categorical_mask,
    cfd_column,
    feature_names,
    featurize,
    features_from_alignments,
)
from qcrispr.scoring import (
    BULGE_PENALTY,
    MismatchModel,
    cfd_score,
    cfd_score_alignment,
    load_cfd_model,
    on_target_proxy,
    pam_factor,
)
from qcrispr.sequence import (
    GUIDE_LEN,
    Site,
    encode,
    find_sites,
    make_demo_genome,
    pam_matches,
    revcomp,
)
from qcrispr.solvers import (
    _apply_mixer,
    _apply_xy_ring,
    _popcount,
    brute_force,
    constrained_annealing,
    cost_diagonal,
    dicke_state,
    greedy,
    qaoa,
    qaoa_state,
    repair_to_cardinality,
    simulated_annealing,
)

# A 20nt spacer that is NOT its own reverse complement, so strand assertions
# cannot pass by accident. ACGT-repeat spacers are palindromic under revcomp.
SPACER = "ACGGTTACAGCTTGACCATA"
PALINDROME_FREE = SPACER != revcomp(SPACER)


# --------------------------------------------------------------------------
# sequence


def test_test_spacer_is_not_self_complementary():
    assert PALINDROME_FREE


def test_revcomp_roundtrip():
    seq = "ACGTTGCANNACGT"
    assert revcomp(revcomp(seq)) == seq
    assert revcomp("AACCGGTT") == "AACCGGTT"[::-1].translate(
        str.maketrans("ACGT", "TGCA")
    )


def test_encode_marks_non_acgt_as_unmatchable():
    codes = encode("ACGTN")
    assert list(codes[:4]) == [0, 1, 2, 3]
    assert codes[4] == 4
    assert not np.any(codes[4] == codes[:4])


def test_pam_matches_iupac():
    assert pam_matches("AGG", "NGG")
    assert pam_matches("TGG", "NGG")
    assert not pam_matches("AGT", "NGG")
    assert pam_matches("AAG", "NAG")


def test_find_sites_forward_coordinates():
    seq = "TTTT" + SPACER + "CGG" + "TTTT"
    sites = find_sites(seq, "c", ("NGG",), both_strands=False)
    assert len(sites) == 1
    site = sites[0]
    assert site.start == 4
    assert site.spacer == SPACER
    assert site.pam == "CGG"
    assert site.strand == "+"


def test_minus_strand_site_maps_back_to_forward_coordinates():
    # Write the reverse complement so the protospacer lives on the minus strand.
    block = revcomp(SPACER + "CGG")
    seq = "TTTTTT" + block + "TTTTTT"
    sites = find_sites(seq, "c", ("NGG",))
    minus = [s for s in sites if s.strand == "-" and s.spacer == SPACER]
    assert len(minus) == 1
    site = minus[0]
    # The spacer occupies forward [start, start+20); its PAM sits to the left.
    assert seq[site.start : site.start + GUIDE_LEN] == revcomp(SPACER)
    assert revcomp(seq[site.start - 3 : site.start]) == "CGG"


def test_site_cut_is_pam_proximal_on_both_strands():
    plus = Site("c", 100, "+", SPACER, "AGG")
    minus = Site("c", 100, "-", SPACER, "AGG")
    assert plus.cut == 117
    assert minus.cut == 103


def test_demo_genome_is_deterministic_and_planted_sites_are_findable():
    seq_a, planted_a = make_demo_genome(length=40_000, seed=3, target_start=20_000)
    seq_b, planted_b = make_demo_genome(length=40_000, seed=3, target_start=20_000)
    assert seq_a == seq_b
    assert planted_a == planted_b
    assert planted_a, "expected planted off-targets"

    # Every planted site must sit in the genome exactly where it was recorded.
    # Protospacer length varies: 21nt for a DNA bulge, 19nt for an RNA bulge.
    for row in planted_a:
        start = row["start"]
        length = len(row["protospacer"])
        assert seq_a[start : start + length] == row["protospacer"]
        assert seq_a[start + length : start + length + 3] == row["pam"]
        assert row["site_start"] == start + length - GUIDE_LEN

    # And the enumerator must find them from the guide sequence alone.
    index = GenomeIndex({"demo_chr": seq_a})
    guide = planted_a[0]["guide"]
    found = {o.site.start for o in index.find_offtargets(guide, max_mismatches=4)}
    expected = {
        r["start"] for r in planted_a
        if r["guide"] == guide and r["mismatches"] <= 4
    }
    assert expected <= found


# --------------------------------------------------------------------------
# scoring


def test_perfect_match_with_canonical_pam_scores_one():
    assert cfd_score(SPACER, SPACER, "AGG") == pytest.approx(1.0)


def test_pam_proximal_mismatch_costs_more_than_distal():
    distal = ("C" if SPACER[0] != "C" else "A") + SPACER[1:]
    proximal = SPACER[:-1] + ("C" if SPACER[-1] != "C" else "A")
    assert cfd_score(SPACER, proximal, "AGG") < cfd_score(SPACER, distal, "AGG")


def test_more_mismatches_never_increase_the_score():
    one = ("C" if SPACER[0] != "C" else "A") + SPACER[1:]
    two = ("C" if SPACER[0] != "C" else "A") + ("C" if SPACER[1] != "C" else "A") + SPACER[2:]
    assert cfd_score(SPACER, two, "AGG") <= cfd_score(SPACER, one, "AGG")


def test_pam_preference_ordering():
    assert pam_factor("AGG") > pam_factor("AAG") > pam_factor("AGA") > pam_factor("ACG")
    assert pam_factor("TTT") < pam_factor("AGT")


def test_cfd_rejects_length_mismatch():
    with pytest.raises(ValueError):
        cfd_score("ACGT", "ACG", "AGG")


def test_on_target_proxy_bounds_and_polyt_penalty():
    balanced = "ACGTACGTACGTACGTACGG"
    polyt = "ACGTTTTACGTACGTACGTG"
    for s in (balanced, polyt):
        assert 0.0 <= on_target_proxy(s) <= 1.0
    assert on_target_proxy(polyt) < on_target_proxy(balanced)


# --------------------------------------------------------------------------
# off-target enumeration


def _offtarget(start: int, cfd: float, mismatches: int = 1, chrom: str = "c"):
    return OffTarget(Site(chrom, start, "+", SPACER, "AGG"), mismatches, cfd)


def _registry(offtarget_lists, window: int = 20) -> LocusRegistry:
    return LocusRegistry.from_cuts(
        (o.locus for offs in offtarget_lists for o in offs), window=window
    )


def test_burden_sums_cfd():
    offs = [_offtarget(100, 0.4), _offtarget(104, 0.1)]
    assert burden(offs) == pytest.approx(0.5)


def test_nearby_cuts_cluster_into_one_locus():
    # Cuts at 117 and 121 are 4bp apart. Note that integer-division bucketing
    # would split them (117//20 = 5, 121//20 = 6); distance clustering must not.
    offs = [_offtarget(100, 0.4), _offtarget(104, 0.1)]
    assert [o.site.cut for o in offs] == [117, 121]
    assert len(locus_keys(offs, _registry([offs], window=20))) == 1
    assert len(locus_keys(offs, _registry([offs], window=2))) == 2


def test_locus_ids_agree_across_guides():
    # The collision the QUBO's quadratic term exists to catch: two different
    # guides cutting essentially the same place must share a locus id.
    guide_a = [_offtarget(100, 0.3)]   # cut 117
    guide_b = [_offtarget(104, 0.2)]   # cut 121
    registry = _registry([guide_a, guide_b], window=20)
    loci_a = locus_keys(guide_a, registry)
    loci_b = locus_keys(guide_b, registry)
    assert loci_a == loci_b
    assert len(loci_a & loci_b) == 1


def test_distant_cuts_stay_separate_loci():
    guide_a = [_offtarget(100, 0.3)]
    guide_b = [_offtarget(9000, 0.2)]
    registry = _registry([guide_a, guide_b], window=20)
    assert not (locus_keys(guide_a, registry) & locus_keys(guide_b, registry))


def test_single_linkage_chains_through_intermediate_cuts():
    # 117 -- 131 -- 145: each step is within 20bp, so all three are one locus.
    offs = [_offtarget(100, 0.3), _offtarget(114, 0.3), _offtarget(128, 0.3)]
    assert [o.site.cut for o in offs] == [117, 131, 145]
    assert len(locus_keys(offs, _registry([offs], window=20))) == 1


def test_unregistered_cut_becomes_its_own_locus():
    registry = _registry([[_offtarget(100, 0.3)]], window=20)
    stranger = [_offtarget(500, 0.3, chrom="other")]
    assert locus_keys(stranger, registry) == frozenset({("other", 517)})


def test_find_offtargets_excludes_the_on_target_site():
    seq = "TTTT" + SPACER + "CGG" + "TTTT"
    index = GenomeIndex({"c": seq})
    site = find_sites(seq, "c", ("NGG",), both_strands=False)[0]
    with_self = index.find_offtargets(SPACER, max_mismatches=0)
    without = index.find_offtargets(SPACER, max_mismatches=0, exclude={site.key})
    assert len(with_self) == len(without) + 1


def test_find_offtargets_rejects_wrong_length_spacer():
    index = GenomeIndex({"c": "ACGT" * 20})
    with pytest.raises(ValueError):
        index.find_offtargets("ACGT")


# --------------------------------------------------------------------------
# bulge-aware alignment


def _bulge_fixture(protospacer: str) -> tuple[str, int]:
    """Embed a protospacer plus PAM, returning the sequence and site start."""
    seq = "TTTTTT" + protospacer + "CGG" + "TTTTTT"
    pam_start = 6 + len(protospacer)
    return seq, pam_start - GUIDE_LEN


def test_dna_bulge_is_found_only_when_bulges_are_enabled():
    # An extra base in the genome: 21nt of DNA against a 20nt guide.
    protospacer = SPACER[:10] + "A" + SPACER[10:]
    assert len(protospacer) == GUIDE_LEN + 1
    seq, site_start = _bulge_fixture(protospacer)

    with_bulges = GenomeIndex({"c": seq}, max_bulges=1).find_offtargets(
        SPACER, max_mismatches=2
    )
    found = [o for o in with_bulges if o.site.start == site_start]
    assert found, "bulge-aware search must find the site"
    assert found[0].bulges == 1
    assert found[0].mismatches == 0
    assert "DNA bulge" in found[0].alignment

    mismatch_only = GenomeIndex({"c": seq}, max_bulges=0).find_offtargets(
        SPACER, max_mismatches=2
    )
    assert not [o for o in mismatch_only if o.site.start == site_start], (
        "a mismatch-only search cannot represent this site at any threshold"
    )


def test_rna_bulge_is_found_only_when_bulges_are_enabled():
    # A missing base in the genome: 19nt of DNA against a 20nt guide.
    protospacer = SPACER[:10] + SPACER[11:]
    assert len(protospacer) == GUIDE_LEN - 1
    seq, site_start = _bulge_fixture(protospacer)

    with_bulges = GenomeIndex({"c": seq}, max_bulges=1).find_offtargets(
        SPACER, max_mismatches=2
    )
    found = [o for o in with_bulges if o.site.start == site_start]
    assert found
    assert found[0].bulges == 1
    assert found[0].mismatches == 0
    assert "RNA bulge" in found[0].alignment

    mismatch_only = GenomeIndex({"c": seq}, max_bulges=0).find_offtargets(
        SPACER, max_mismatches=2
    )
    assert not [o for o in mismatch_only if o.site.start == site_start]


def test_bulge_score_is_the_pam_factor_times_the_bulge_penalty():
    # A zero-mismatch bulge alignment has no mismatch terms, so its score is
    # exactly the PAM factor times the (unvalidated) bulge penalty. This pins
    # down that bulge sites are penalised rather than scored as perfect.
    protospacer = SPACER[:10] + "A" + SPACER[10:]
    seq, site_start = _bulge_fixture(protospacer)
    hits = GenomeIndex({"c": seq}, max_bulges=1).find_offtargets(
        SPACER, max_mismatches=0
    )
    found = [o for o in hits if o.site.start == site_start][0]
    assert found.cfd == pytest.approx(pam_factor("CGG") * BULGE_PENALTY)
    assert found.cfd < pam_factor("CGG")


def test_exact_alignment_is_preferred_over_a_bulge_reading():
    # A perfect 20nt match must be reported as exact even though the index
    # also holds 19nt and 21nt windows that could be force-fit with a bulge.
    seq, site_start = _bulge_fixture(SPACER)
    hits = GenomeIndex({"c": seq}, max_bulges=1).find_offtargets(
        SPACER, max_mismatches=4
    )
    found = [o for o in hits if o.site.start == site_start][0]
    assert found.bulges == 0
    assert found.mismatches == 0
    assert found.alignment == "exact"
    assert found.cfd == pytest.approx(1.0)


def test_bulge_budget_zero_leaves_only_mismatch_windows():
    seq, _ = _bulge_fixture(SPACER)
    index = GenomeIndex({"c": seq}, max_bulges=0)
    assert index.lengths == (GUIDE_LEN,)
    index_b = GenomeIndex({"c": seq}, max_bulges=1)
    assert index_b.lengths == (GUIDE_LEN - 1, GUIDE_LEN, GUIDE_LEN + 1)


def test_demo_genome_plants_bulges_and_all_are_recoverable():
    seq, planted = make_demo_genome(length=120_000, seed=7, target_start=50_000)
    bulged = [r for r in planted if r["bulge"] != "none"]
    assert bulged, "the demo genome should plant bulge sites"
    assert {r["bulge"] for r in bulged} == {"dna", "rna"}

    index = GenomeIndex({"demo_chr": seq}, max_bulges=1)
    by_guide: dict[str, set[int]] = {}
    for row in bulged:
        guide = row["guide"]
        if guide not in by_guide:
            by_guide[guide] = {
                o.site.start
                for o in index.find_offtargets(guide, max_mismatches=4, min_cfd=0.0)
            }
        assert row["site_start"] in by_guide[guide], (
            f"missed planted {row['bulge']} bulge at {row['site_start']}"
        )


# --------------------------------------------------------------------------
# QUBO


def _candidate(start: int, burden_value: float, eff: float, loci) -> GuideCandidate:
    """A GuideCandidate with hand-set numbers, for testing the QUBO directly."""
    return GuideCandidate(
        site=Site("c", start, "+", SPACER, "AGG"),
        efficiency=eff,
        offtargets=[],
        burden=burden_value,
        loci=frozenset(loci),
    )


def test_energy_matches_the_matrix_form_including_offset():
    cands = [
        _candidate(0, 1.0, 0.5, [("c", 1)]),
        _candidate(1000, 0.5, 0.2, [("c", 1)]),
    ]
    qubo = build_guide_qubo(cands, k=1, w_shared=1.0, w_spacing=0.0, penalty=10.0)
    assert qubo.offset != 0.0
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        xv = np.array(x, dtype=float)
        assert qubo.energy(x) == pytest.approx(float(xv @ qubo.Q @ xv + qubo.offset))


def test_optimum_respects_the_cardinality_constraint():
    rng = np.random.default_rng(0)
    for _ in range(5):
        cands = [
            _candidate(i * 1000, float(rng.random()), float(rng.random()),
                       [("c", int(rng.integers(0, 4)))])
            for i in range(10)
        ]
        for k in (1, 3, 5):
            qubo = build_guide_qubo(cands, k=k)
            assert qubo.cardinality(brute_force(qubo).x) == k


def test_shared_loci_create_real_off_diagonal_couplings():
    cands = [
        _candidate(0, 0.5, 0.5, [("c", 7)]),
        _candidate(1000, 0.5, 0.5, [("c", 7)]),
        _candidate(2000, 0.5, 0.5, [("c", 99)]),
    ]
    qubo = build_guide_qubo(cands, k=2, w_shared=1.0, w_spacing=0.0, penalty=0.0)
    # With the cardinality penalty switched off, only the colliding pair couples.
    assert qubo.Q[0, 1] > 0
    assert qubo.Q[0, 2] == pytest.approx(0.0)


def test_pair_penalty_can_override_the_greedy_choice():
    # Guides 0 and 1 have the lowest burden but collide at one locus; guides 2
    # and 3 are worse on their own and collide with nobody. This is the case
    # that makes the problem combinatorial rather than a sort.
    cands = [
        _candidate(0, 0.00, 1.0, [("c", 5)]),
        _candidate(1000, 0.00, 1.0, [("c", 5)]),
        _candidate(2000, 0.10, 1.0, [("c", 50)]),
        _candidate(3000, 0.10, 1.0, [("c", 60)]),
    ]
    greedy = build_guide_qubo(cands, k=2, w_shared=0.0, w_spacing=0.0)
    coupled = build_guide_qubo(cands, k=2, w_shared=5.0, w_spacing=0.0)
    assert sorted(brute_force(greedy).support) == [0, 1]
    assert sorted(brute_force(coupled).support) != [0, 1]


def test_spacing_penalty_separates_nearby_cuts():
    # Two guides 10bp apart, two far away. With a spacing penalty the close
    # pair should not be chosen together.
    cands = [
        _candidate(0, 0.0, 1.0, []),
        _candidate(10, 0.0, 1.0, []),
        _candidate(5000, 0.05, 1.0, []),
        _candidate(9000, 0.05, 1.0, []),
    ]
    spaced = build_guide_qubo(cands, k=2, w_shared=0.0, w_spacing=5.0, min_spacing=50)
    assert sorted(brute_force(spaced).support) != [0, 1]


def test_build_guide_qubo_validates_k():
    cands = [_candidate(0, 0.5, 0.5, [])]
    with pytest.raises(ValueError):
        build_guide_qubo(cands, k=0)
    with pytest.raises(ValueError):
        build_guide_qubo(cands, k=2)
    with pytest.raises(ValueError):
        build_guide_qubo([], k=1)


# --------------------------------------------------------------------------
# solvers


def _random_candidates(n: int, seed: int):
    rng = np.random.default_rng(seed)
    return [
        _candidate(i * 1000, float(rng.random()), float(rng.random()),
                   [("c", int(rng.integers(0, 5)))])
        for i in range(n)
    ]


def _random_qubo(n: int, k: int, seed: int, penalty: float | None = None):
    return build_guide_qubo(_random_candidates(n, seed), k=k, penalty=penalty)


def test_cost_diagonal_indexing_matches_energy():
    qubo = _random_qubo(6, 2, seed=1)
    diag = cost_diagonal(qubo)
    rng = np.random.default_rng(2)
    for _ in range(20):
        x = rng.integers(0, 2, size=qubo.n)
        index = int(sum(int(b) << i for i, b in enumerate(x)))
        assert diag[index] == pytest.approx(qubo.energy(x))


def test_mixer_is_an_rx_rotation():
    # RX(pi) on |0> moves all amplitude to |1>.
    state = np.array([1.0 + 0j, 0.0 + 0j])
    _apply_mixer(state, 1, np.pi / 2)
    assert abs(state[0]) == pytest.approx(0.0, abs=1e-12)
    assert abs(state[1]) == pytest.approx(1.0)


def test_mixer_preserves_norm_on_many_qubits():
    rng = np.random.default_rng(7)
    n = 5
    state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    state /= np.linalg.norm(state)
    _apply_mixer(state, n, 0.37)
    assert float(np.linalg.norm(state)) == pytest.approx(1.0)


def test_qaoa_state_stays_normalised():
    qubo = _random_qubo(6, 2, seed=3)
    diag = cost_diagonal(qubo)
    rng = np.random.default_rng(4)
    for p in (1, 2, 3):
        params = rng.uniform(0, np.pi, 2 * p)
        state = qaoa_state(params, diag, qubo.n)
        assert float(np.sum(np.abs(state) ** 2)) == pytest.approx(1.0)


def test_zero_depth_qaoa_is_the_uniform_superposition():
    qubo = _random_qubo(5, 2, seed=5)
    diag = cost_diagonal(qubo)
    probs = np.abs(qaoa_state(np.array([]), diag, qubo.n)) ** 2
    assert probs == pytest.approx(np.full(1 << qubo.n, 1.0 / (1 << qubo.n)))


def test_no_solver_beats_the_exact_optimum():
    for seed in range(3):
        qubo = _random_qubo(8, 3, seed=seed)
        optimum = brute_force(qubo).energy
        sa = simulated_annealing(qubo, restarts=5, sweeps=100, seed=seed)
        q = qaoa(qubo, p=2, restarts=2, seed=seed)
        assert sa.energy >= optimum - 1e-9
        assert q.energy >= optimum - 1e-9


def test_brute_force_and_qaoa_refuse_oversized_problems():
    qubo = _random_qubo(4, 2, seed=0)
    with pytest.raises(ValueError):
        brute_force(qubo, max_n=3)
    with pytest.raises(ValueError):
        qaoa(qubo, max_n=3)


# --------------------------------------------------------------------------
# the constrained (XY mixer / Dicke state) route


def test_popcount_matches_python():
    values = np.arange(256, dtype=np.int64)
    assert list(_popcount(values)) == [bin(v).count("1") for v in values]


def test_dicke_state_is_uniform_over_weight_k_strings():
    from math import comb

    n, k = 6, 3
    state = dicke_state(n, k)
    weights = _popcount(np.arange(1 << n, dtype=np.int64))
    probs = np.abs(state) ** 2
    assert float(probs.sum()) == pytest.approx(1.0)
    assert int(np.count_nonzero(probs)) == comb(n, k)
    assert float(probs[weights != k].sum()) == pytest.approx(0.0, abs=1e-15)
    assert probs[weights == k] == pytest.approx(1.0 / comb(n, k))


def test_dicke_state_rejects_impossible_weight():
    with pytest.raises(ValueError):
        dicke_state(3, 4)


def test_xy_mixer_conserves_hamming_weight():
    # The property the whole constrained route rests on: a Dicke start can
    # never leak probability outside the exactly-k subspace, at any beta.
    n, k = 5, 2
    state = dicke_state(n, k)
    weights = _popcount(np.arange(1 << n, dtype=np.int64))
    for beta in (0.3, 1.1, 2.7, -0.8):
        _apply_xy_ring(state, n, beta)
        probs = np.abs(state) ** 2
        assert float(probs.sum()) == pytest.approx(1.0)
        assert float(probs[weights != k].sum()) == pytest.approx(0.0, abs=1e-12)


def test_xy_mixer_actually_moves_amplitude():
    # Conserving weight is worthless if the mixer is secretly the identity.
    n, k = 4, 2
    state = dicke_state(n, k)
    before = state.copy()
    _apply_xy_ring(state, n, 0.7)
    assert not np.allclose(state, before)


def test_qaoa_xy_stays_inside_the_feasible_subspace():
    k = 3
    objective = _random_qubo(8, k, seed=0, penalty=0.0)
    result = qaoa(objective, p=2, restarts=1, seed=0, mixer="xy", k=k)
    assert int(result.x.sum()) == k
    assert result.extra["feasible_mass"] == pytest.approx(1.0)
    assert result.name == "qaoa_xy"


def test_qaoa_xy_never_beats_the_constrained_optimum():
    k = 3
    for seed in range(3):
        cands = _random_candidates(8, seed)
        penalised = build_guide_qubo(cands, k=k)
        objective = build_guide_qubo(cands, k=k, penalty=0.0)
        optimum = brute_force(penalised).energy
        result = qaoa(objective, p=2, restarts=1, seed=seed, mixer="xy", k=k)
        assert result.energy >= optimum - 1e-9


def test_penalised_and_objective_energies_agree_on_feasible_points():
    # The two encodings must coincide wherever the constraint holds, otherwise
    # comparing the x-mixer and xy-mixer energies is meaningless.
    k = 3
    cands = _random_candidates(7, seed=11)
    penalised = build_guide_qubo(cands, k=k)
    objective = build_guide_qubo(cands, k=k, penalty=0.0)

    rng = np.random.default_rng(12)
    for _ in range(10):
        x = np.zeros(len(cands), dtype=np.int64)
        x[rng.choice(len(cands), size=k, replace=False)] = 1
        assert penalised.energy(x) == pytest.approx(objective.energy(x))

    infeasible = np.zeros(len(cands), dtype=np.int64)
    infeasible[:k - 1] = 1
    assert penalised.energy(infeasible) > objective.energy(infeasible)


def test_qaoa_validates_mixer_arguments():
    qubo = _random_qubo(5, 2, seed=0)
    with pytest.raises(ValueError):
        qaoa(qubo, mixer="nonsense")
    with pytest.raises(ValueError):
        qaoa(qubo, mixer="xy")  # no k
    with pytest.raises(ValueError):
        qaoa_state(np.array([0.1, 0.1]), cost_diagonal(qubo), qubo.n, mixer="xy")


# --------------------------------------------------------------------------
# the published CFD tables


DATA = Path(__file__).resolve().parent.parent / "data"
CFD_MISMATCH = DATA / "cfd_mismatch.tsv"
CFD_PAM = DATA / "cfd_pam.tsv"
needs_cfd = pytest.mark.skipif(
    not (CFD_MISMATCH.exists() and CFD_PAM.exists()),
    reason="run scripts/import_cfd.py first",
)


@needs_cfd
def test_published_table_loads_with_the_canonical_shape():
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    assert model.is_published
    assert len(model.table) == 12 * 20
    assert len(model.pam) == 16


@needs_cfd
def test_published_weights_match_known_published_values():
    # Spot checks against values verified in the source tables. The key detail
    # is the convention: a CFD key 'rA:dG,1' names the complement of the base
    # seen in the protospacer, so it is stored here as guide A vs observed C.
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    assert model.retention(1, "A", "C") == pytest.approx(0.857142857)
    assert model.pam_factor("AGG") == pytest.approx(1.0)
    assert model.pam_factor("CAG") == pytest.approx(0.259259259)
    assert model.pam_factor("TGA") == pytest.approx(0.069444444)


@needs_cfd
def test_pam_factor_ignores_the_first_base():
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    assert model.pam_factor("AGG") == model.pam_factor("TGG")
    assert model.pam_factor("AAA") == pytest.approx(0.0)


@needs_cfd
def test_published_model_refuses_to_fall_back_silently():
    # A missing cell must raise, not quietly return a parameterised guess:
    # mixing the two models would make scores untraceable.
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    with pytest.raises(KeyError):
        model.retention(21, "A", "C")


@needs_cfd
def test_published_model_scores_a_perfect_match_as_one():
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    assert cfd_score(SPACER, SPACER, "AGG", model=model) == pytest.approx(1.0)


@needs_cfd
def test_parameterisation_is_measurably_worse_than_published():
    # Documents the gap rather than asserting the approximation is fine.
    published = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    approx_model = MismatchModel()
    errors = [
        abs(approx_model.retention(pos, g, d) - value)
        for (pos, g, d), value in published.table.items()
    ]
    mean_error = sum(errors) / len(errors)
    assert mean_error > 0.1, (
        "if the parameterisation got this close to published CFD, re-check "
        "that the published table is actually being loaded"
    )


# --------------------------------------------------------------------------
# metrics and features for the measured-data evaluation


def test_average_precision_matches_sklearn():
    # The whole evaluation rests on this metric, so it is checked against the
    # reference implementation rather than trusted.
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(0)
    for _ in range(10):
        n = int(rng.integers(50, 400))
        labels = (rng.random(n) < 0.05).astype(np.int8)
        if labels.sum() == 0:
            labels[0] = 1
        scores = rng.random(n)
        assert average_precision(labels, scores) == pytest.approx(
            average_precision_score(labels, scores)
        )


def test_average_precision_handles_ties():
    """Continuous random scores never tie, so they never tested this.

    The implementation used to step once per row, which breaks ties in
    whatever order they arrived and credits a positive for beating negatives
    it only drew with. It is not a corner case here: CFD is a product of
    table lookups and the trained models put two thirds of all sites on one
    value, so the inflation it caused was 0.024 on the CFD baseline.
    """
    from sklearn.metrics import average_precision_score

    cases = [
        # Every score identical, so the only honest answer is the base rate.
        (np.array([0, 1, 0, 1, 0, 1, 0, 0], np.int8), np.zeros(8), 3 / 8),
        (np.array([1, 1, 0, 0, 0, 0], np.int8), np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]), None),
        (np.array([1, 1, 0, 0, 0, 0], np.int8), np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), 1.0),
        (
            np.array([0, 1, 0, 1, 0, 0, 1, 0], np.int8),
            np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.9, 0.1, 0.5]),
            None,
        ),
    ]
    for labels, scores, expected in cases:
        mine = average_precision(labels, scores)
        assert mine == pytest.approx(average_precision_score(labels, scores))
        if expected is not None:
            assert mine == pytest.approx(expected)


def test_average_precision_matches_sklearn_on_heavily_tied_scores():
    """Randomised, but rounded hard so ties dominate."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(11)
    for _ in range(10):
        n = int(rng.integers(200, 900))
        labels = (rng.random(n) < 0.04).astype(np.int8)
        if labels.sum() == 0:
            labels[0] = 1
        # One decimal place, so a few hundred rows share ten values.
        scores = np.round(rng.random(n), 1)
        assert average_precision(labels, scores) == pytest.approx(
            average_precision_score(labels, scores)
        )


def test_average_precision_is_one_for_a_perfect_ranking():
    labels = np.array([1, 1, 0, 0, 0], dtype=np.int8)
    assert average_precision(labels, np.array([9.0, 8.0, 1.0, 0.5, 0.0])) == pytest.approx(1.0)


def test_average_precision_undefined_without_both_classes():
    assert np.isnan(average_precision(np.zeros(5, np.int8), np.arange(5.0)))
    assert np.isnan(average_precision(np.ones(5, np.int8), np.arange(5.0)))


def test_spearman_matches_scipy_including_ties():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(1)
    for _ in range(10):
        n = int(rng.integers(20, 200))
        x = rng.random(n)
        # Heavy ties on y, which is the realistic case: most read counts are 0.
        y = np.where(rng.random(n) < 0.8, 0.0, rng.random(n) * 100)
        assert spearman(x, y) == pytest.approx(float(spearmanr(x, y).statistic))


def test_spearman_is_one_for_a_monotone_relationship():
    x = np.arange(10.0)
    assert spearman(x, 3 * x + 1) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)


def test_guide_folds_partition_every_guide_exactly_once():
    folds = guide_folds(110, 10, seed=0)
    assert len(folds) == 10
    combined = np.concatenate(folds)
    assert sorted(combined.tolist()) == list(range(110))
    for a_index, a in enumerate(folds):
        for b in folds[a_index + 1 :]:
            assert not set(a.tolist()) & set(b.tolist())


def _tiny_dataset(reads) -> OffTargetDataset:
    guide = SPACER + "AGG"
    protos = [guide, "C" + guide[1:], guide[:19] + "A" + guide[20:]]
    return OffTargetDataset(
        guides=np.array([guide]),
        guide_idx=np.zeros(len(protos), dtype=np.int16),
        proto=np.vstack([encode(p) for p in protos]),
        reads=np.asarray(reads, dtype=np.float32),
        distance=np.array([0, 1, 1], dtype=np.uint8),
    )


def test_dataset_labels_respect_the_threshold():
    dataset = _tiny_dataset([500.0, 50.0, 0.0])
    assert list(dataset.labels(100.0)) == [1, 0, 0]
    assert list(dataset.labels(10.0)) == [1, 1, 0]


@needs_cfd
def test_featurised_cfd_column_matches_the_scorer():
    # The cfd feature must equal what scoring.py computes for the same
    # alignment, or the baseline and the model see different quantities.
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    dataset = _tiny_dataset([500.0, 50.0, 0.0])
    matrix = featurize(dataset, model)
    assert matrix.shape == (3, len(feature_names(extended=True)))
    assert featurize(dataset, model, extended=False).shape == (3, len(FEATURE_NAMES))
    # The cfd column must sit at the same index in both variants, since the
    # extended columns are appended rather than interleaved.
    assert np.allclose(
        cfd_column(matrix), cfd_column(featurize(dataset, model, extended=False))
    )

    guide = str(dataset.guides[0])
    for row in range(len(dataset)):
        protospacer = "".join("ACGTN"[c] for c in dataset.proto[row])
        triples = [
            (i + 1, g, d)
            for i, (g, d) in enumerate(zip(guide[:20], protospacer[:20]))
            if g != d
        ]
        expected = cfd_score_alignment(triples, protospacer[20:], model=model)
        assert cfd_column(matrix)[row] == pytest.approx(expected, rel=1e-5)


@needs_cfd
def test_perfect_match_features_are_self_consistent():
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    dataset = _tiny_dataset([500.0, 50.0, 0.0])
    matrix = featurize(dataset, model)
    names = {name: i for i, name in enumerate(FEATURE_NAMES)}
    # Row 0 is the on-target: no mismatches, canonical PAM, CFD 1.0.
    assert matrix[0, names["mismatch_count"]] == 0
    assert matrix[0, names["cfd"]] == pytest.approx(1.0)
    assert matrix[0, names["retention_product"]] == pytest.approx(1.0)
    assert matrix[0, names["retention_deficit"]] == pytest.approx(0.0)
    # Row 1 has one mismatch at position 1, far from the PAM.
    assert matrix[1, names["mismatch_count"]] == 1
    assert matrix[1, names["most_pam_distal_mm"]] == 1
    assert matrix[1, names["mm_pos_1_5"]] == 1


@needs_cfd
def test_per_position_columns_encode_mismatch_identity():
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    dataset = _tiny_dataset([500.0, 50.0, 0.0])
    matrix = featurize(dataset, model, extended=True)
    names = feature_names(extended=True)
    first = names.index("mm_type_pos_1")

    # Row 0 is the on-target: every position a match, so every column is 0.
    assert matrix[0, first : first + 20].max() == 0
    # Row 1 has one mismatch at position 1 only.
    assert matrix[1, first] > 0
    assert matrix[1, first + 1 : first + 20].max() == 0
    # Codes stay inside the range a categorical split can use.
    block = matrix[:, first : first + 20]
    assert block.min() >= 0 and block.max() <= 12


def test_categorical_mask_marks_only_the_position_columns():
    mask = categorical_mask(extended=True)
    names = feature_names(extended=True)
    assert mask.sum() == 20
    assert all(names[i].startswith("mm_type_pos_") for i in np.flatnonzero(mask))
    assert not categorical_mask(extended=False).any()


@needs_cfd
def test_both_feature_paths_agree_on_mismatch_only_sites():
    # There are now two featurisers: a vectorised one over fixed-width arrays
    # and a per-record one that can express bulges. On mismatch-only input
    # they must produce identical numbers, or the bulge evaluation and the
    # main evaluation are measuring different things.
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    dataset = _tiny_dataset([500.0, 50.0, 0.0])
    array_path = featurize(dataset, model, extended=True)

    guide = str(dataset.guides[0])
    records = []
    for row in range(len(dataset)):
        observed = "".join("ACGTN"[c] for c in dataset.proto[row])
        mismatches = [
            (i + 1, guide[i], observed[i])
            for i in range(20)
            if guide[i] != observed[i]
        ]
        records.append((guide[:20], mismatches, observed[20:], None, 0, 0))
    record_path = features_from_alignments(records, model, extended=True)

    shared = len(feature_names(extended=True))
    assert record_path.shape[1] == shared + len(BULGE_FEATURE_NAMES)
    np.testing.assert_allclose(
        record_path[:, :shared], array_path, rtol=1e-5, atol=1e-6
    )
    # With no bulge, every bulge column is zero.
    assert record_path[:, shared:].max() == 0


@needs_cfd
def test_bulge_columns_describe_the_gap():
    model = load_cfd_model(CFD_MISMATCH, CFD_PAM)
    names = alignment_feature_names(extended=False)
    records = [
        (SPACER, [], "AGG", None, 0, 0),
        (SPACER, [], "AGG", "dna", 7, 1),
        (SPACER, [], "AGG", "rna", 15, 1),
        (SPACER, [], "AGG", "both", 4, 2),
    ]
    matrix = features_from_alignments(records, model, extended=False)
    column = {name: i for i, name in enumerate(names)}

    assert matrix[0, column["n_bulges"]] == 0
    assert matrix[1, column["bulge_is_dna"]] == 1
    assert matrix[1, column["bulge_is_rna"]] == 0
    assert matrix[1, column["bulge_position"]] == 7
    assert matrix[1, column["bulge_distance_from_pam"]] == 13
    assert matrix[2, column["bulge_is_rna"]] == 1
    assert matrix[2, column["bulge_position"]] == 15
    # An alignment with gaps on both sides sets both flags and counts both.
    assert matrix[3, column["bulge_is_dna"]] == 1
    assert matrix[3, column["bulge_is_rna"]] == 1
    assert matrix[3, column["n_bulges"]] == 2

    # The cfd column must not carry a bulge penalty: all four are perfect
    # matches on their aligned positions, so all four score the same.
    for row in (1, 2, 3):
        assert matrix[0, column["cfd"]] == pytest.approx(matrix[row, column["cfd"]])


@needs_cfd
def test_parse_alignment_handles_both_gap_directions():
    # A gap in the guide means an extra DNA base; a gap in the off-target
    # means the DNA is missing one. Guide positions must be counted over the
    # ungapped spacer, since that is how CFD indexes its weights.
    guide = "G" * 20 + "NGG"

    # DNA bulge: an extra base inserted into the observed sequence.
    parsed = parse_alignment("G" * 10 + "-" + "G" * 10 + "NGG", "G" * 21 + "AGG")
    assert parsed is not None
    spacer, mismatches, pam, kind, position, n_bulges = parsed
    assert spacer == "G" * 20 and pam == "AGG"
    assert kind == "dna" and n_bulges == 1 and mismatches == []

    # RNA bulge: the observed sequence is missing a base the guide has.
    parsed = parse_alignment(guide, "G" * 10 + "-" + "G" * 9 + "AGG")
    assert parsed is not None
    spacer, mismatches, pam, kind, position, n_bulges = parsed
    assert kind == "rna" and n_bulges == 1 and position == 11
    assert mismatches == []

    # A mismatch after a gap must be numbered by ungapped guide position.
    parsed = parse_alignment(guide, "G" * 10 + "-" + "G" * 8 + "A" + "AGG")
    assert parsed is not None
    _, mismatches, _, kind, _, _ = parsed
    assert kind == "rna"
    assert mismatches == [(20, "G", "A")]


def test_parse_alignment_rejects_malformed_rows():
    assert parse_alignment("GGG", "GG") is None            # length mismatch
    assert parse_alignment("G" * 23, "G" * 20 + "A-G") is None  # gap in the PAM
    assert parse_alignment("G" * 10, "G" * 10) is None     # spacer too short


def test_featurize_refuses_the_parameterised_model():
    # Training on approximate weights and reporting it as CFD-based would be
    # untraceable, so this is a hard error rather than a warning.
    dataset = _tiny_dataset([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="published CFD"):
        featurize(dataset, MismatchModel())


# --------------------------------------------------------------------------
# the fair classical baselines


def test_greedy_selects_exactly_k():
    objective = _random_qubo(10, 3, seed=0, penalty=0.0)
    result = greedy(objective, 3)
    assert int(result.x.sum()) == 3
    assert result.energy == pytest.approx(objective.energy(result.x))


def test_greedy_is_not_always_optimal():
    # The instance family has to be able to defeat greedy, or no result about
    # any other solver on it means anything.
    #
    # Note that greedy here is strong: it re-evaluates the full quadratic
    # objective at every step, so the obvious trap (two cheap guides that
    # collide) does not catch it -- it simply declines the second one. Only a
    # linear-only ranker, like `design.prefilter`, falls for that.
    #
    # What does defeat it is a decoy. Guide 0 is the best single choice and
    # collides with everything, so taking it first forecloses the genuinely
    # best pair {2, 3}, which collides with nothing:
    #
    #   singles: 0 -> -1.0,  1 -> 0.0,  2 -> -0.6,  3 -> -0.6
    #   pairs:   {0,j} carry +1.0 collision, {2,3} carries none
    #   so {2,3} = -1.2 beats greedy's {0,2} = -0.6
    cands = [
        _candidate(0, 0.00, 1.0, [("c", 1), ("c", 2), ("c", 3)]),
        _candidate(1000, 0.05, 1.0, [("c", 1)]),
        _candidate(2000, 0.02, 1.0, [("c", 2)]),
        _candidate(3000, 0.02, 1.0, [("c", 3)]),
    ]
    objective = build_guide_qubo(cands, k=2, w_shared=1.0, w_spacing=0.0, penalty=0.0)
    penalised = build_guide_qubo(cands, k=2, w_shared=1.0, w_spacing=0.0)

    greedy_result = greedy(objective, 2)
    exact = brute_force(penalised)
    assert sorted(exact.support) == [2, 3]
    assert 0 in greedy_result.support
    assert greedy_result.energy > exact.energy + 1e-9


def test_constrained_annealing_stays_feasible_and_never_beats_the_optimum():
    k = 4
    for seed in range(3):
        cands = _random_candidates(12, seed)
        penalised = build_guide_qubo(cands, k=k)
        objective = build_guide_qubo(cands, k=k, penalty=0.0)
        optimum = brute_force(penalised).energy
        result = constrained_annealing(objective, k, restarts=5, sweeps=100, seed=seed)
        assert int(result.x.sum()) == k
        assert result.energy >= optimum - 1e-9


def test_swap_delta_matches_full_recomputation():
    # The swap neighbourhood is driven by an incremental delta; if that formula
    # is wrong the search silently explores the wrong landscape.
    objective = _random_qubo(9, 3, seed=5, penalty=0.0)
    Q = objective.Q
    rng = np.random.default_rng(6)
    x = np.zeros(objective.n)
    x[rng.choice(objective.n, size=3, replace=False)] = 1.0
    qx = Q @ x
    for i in np.flatnonzero(x):
        for j in np.flatnonzero(x == 0):
            i, j = int(i), int(j)
            delta = 2.0 * (qx[j] - qx[i]) + Q[i, i] + Q[j, j] - 2.0 * Q[i, j]
            y = x.copy()
            y[i], y[j] = 0.0, 1.0
            assert delta == pytest.approx(objective.energy(y) - objective.energy(x))


def test_repair_fixes_both_too_many_and_too_few():
    objective = _random_qubo(8, 3, seed=7, penalty=0.0)
    too_many = np.ones(8, dtype=np.int64)
    too_few = np.zeros(8, dtype=np.int64)
    assert int(repair_to_cardinality(too_many, objective, 3).sum()) == 3
    assert int(repair_to_cardinality(too_few, objective, 3).sum()) == 3


def test_repair_leaves_a_feasible_solution_alone():
    objective = _random_qubo(8, 3, seed=8, penalty=0.0)
    x = np.zeros(8, dtype=np.int64)
    x[[1, 4, 6]] = 1
    assert np.array_equal(repair_to_cardinality(x, objective, 3), x)


def test_phase_rescaling_is_recorded():
    qubo = _random_qubo(6, 2, seed=0)
    result = qaoa(qubo, p=1, restarts=1, seed=0)
    assert result.extra["phase_scale"] > 1.0
    assert result.name == "qaoa_x"


# ---------------------------------------------------------------- pooled CSVs

ALIGNED_HEADER = (
    "sgRNA,chrom,SiteWindow,Align.strand,Align.chromStart,Align.chromEnd,"
    "Align.off-target,Align.sgRNA,Align.#Mismatches,Align.#Bulges,reads"
)
GUIDE_A = "GACCCCCTCCACCCCGCCTCNGG"
GUIDE_B = "GAACACAAAGCATAGACTGCNGG"


def _aligned_row(
    guide: str,
    site: str,
    reads: float,
    aligned_guide: str | None = None,
    chrom: str = "chr1",
    start: int = 1000,
):
    """One row in the gapped-alignment CSV format every measured file uses."""
    return ",".join(
        [
            guide,
            chrom,
            "N" * 73,
            "+",
            str(start),
            str(start + 23),
            site,
            aligned_guide or guide,
            "3",
            "0",
            str(reads),
        ]
    )


def _write_aligned(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join([ALIGNED_HEADER, *rows]) + "\n")
    return path


def test_pooling_one_file_matches_the_single_file_loader(tmp_path):
    """A one-path pool must be byte-identical to the original loader.

    The published numbers came from load_aligned_csv, so if pooling perturbs
    the random stream or the row order it silently invalidates them.
    """
    from qcrispr.data import load_aligned_csv, load_aligned_csvs

    rows = [
        _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", r)
        for r in (0.0, 5.0, 0.0, 300.0, 0.0, 0.0, 12.0)
    ]
    path = _write_aligned(tmp_path / "one.csv", rows)

    single = load_aligned_csv(path, "reads", threshold=0.0, negative_rate=0.4, seed=3)
    pooled = load_aligned_csvs(
        [path], "reads", threshold=0.0, negative_rate=0.4, seed=3, dedupe=False
    )
    assert single[0] == pooled[0]
    assert np.array_equal(single[1], pooled[1])
    assert np.array_equal(single[2], pooled[2])
    assert np.array_equal(single[3], pooled[3])
    assert single[4] == pooled[4]


def test_duplicate_sites_across_files_are_counted_once(tmp_path):
    from qcrispr.data import load_aligned_csvs

    site = "GACCCTGTCCACCCCACCTCAGG"
    first = _write_aligned(tmp_path / "a.csv", [_aligned_row(GUIDE_A, site, 40.0)])
    second = _write_aligned(tmp_path / "b.csv", [_aligned_row(GUIDE_A, site, 40.0)])

    stats: dict = {}
    records, labels, _, guide_ids, _ = load_aligned_csvs(
        [first, second], "reads", threshold=0.0, stats=stats
    )
    assert len(records) == 1
    assert stats["duplicates"] == 1
    assert stats["upgraded"] == 0
    assert stats["guides"] == 1
    assert labels.tolist() == [1]
    assert guide_ids.tolist() == [0]


def test_a_site_detected_by_the_second_study_is_labelled_active(tmp_path):
    """Dedup keeps the strongest label, not the first one read.

    One group missing a site is weaker evidence than another group finding it,
    and first-wins would let file order decide the label.
    """
    from qcrispr.data import load_aligned_csvs

    site = "GACCCTGTCCACCCCACCTCAGG"
    missed = _write_aligned(tmp_path / "missed.csv", [_aligned_row(GUIDE_A, site, 0.0)])
    found = _write_aligned(tmp_path / "found.csv", [_aligned_row(GUIDE_A, site, 90.0)])

    stats: dict = {}
    _, labels, _, _, _ = load_aligned_csvs(
        [missed, found], "reads", threshold=0.0, stats=stats
    )
    assert labels.tolist() == [1]
    assert stats["upgraded"] == 1

    # And the reverse order must reach the same label, or file order decides it.
    _, reversed_labels, _, _, _ = load_aligned_csvs(
        [found, missed], "reads", threshold=0.0
    )
    assert reversed_labels.tolist() == [1]


def test_pooling_shares_one_guide_index_across_files(tmp_path):
    from qcrispr.data import load_aligned_csvs

    first = _write_aligned(
        tmp_path / "a.csv",
        [
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 40.0),
            _aligned_row(GUIDE_B, "AAACATAAAGCATAGACTGCAAA", 4.0),
        ],
    )
    second = _write_aligned(
        tmp_path / "b.csv",
        [_aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCTGG", 7.0)],
    )

    stats: dict = {}
    _, _, _, guide_ids, _ = load_aligned_csvs(
        [first, second], "reads", threshold=0.0, stats=stats
    )
    assert stats["guides"] == 2
    # The third row is guide A again, so it must reuse A's id rather than
    # restarting the index per file.
    assert guide_ids.tolist() == [0, 1, 0]


def test_excluded_guides_are_dropped_from_every_pooled_file(tmp_path):
    """Leakage control has to hold across the pool, not just the first file."""
    from qcrispr.data import load_aligned_csvs

    first = _write_aligned(
        tmp_path / "a.csv", [_aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 40.0)]
    )
    second = _write_aligned(
        tmp_path / "b.csv", [_aligned_row(GUIDE_B, "AAACATAAAGCATAGACTGCAAA", 4.0)]
    )

    records, _, _, _, _ = load_aligned_csvs(
        [first, second], "reads", threshold=0.0, exclude_guides={GUIDE_B}
    )
    assert len(records) == 1


# ------------------------------------------------------- paired model comparison


def test_paired_difference_is_exactly_zero_for_identical_scores():
    from qcrispr.evaluate import bootstrap_paired_difference

    rng = np.random.default_rng(0)
    labels = (rng.random(2000) < 0.03).astype(np.int8)
    scores = rng.random(2000)
    diff, low, high, wins = bootstrap_paired_difference(
        labels, scores, scores.copy(), n_boot=200, seed=1
    )
    assert diff == 0.0
    assert low == 0.0 and high == 0.0
    assert wins == 0.0


def test_paired_difference_clears_zero_when_one_model_is_better():
    """The point of pairing: a real gain shows even when intervals overlap.

    Each model's own bootstrap interval is wide at this positive count. The
    paired interval must still exclude zero, or the statistic cannot detect
    anything this benchmark is likely to produce.
    """
    from qcrispr.evaluate import bootstrap_average_precision, bootstrap_paired_difference

    rng = np.random.default_rng(3)
    labels = (rng.random(4000) < 0.02).astype(np.int8)
    noise = rng.random(4000)
    weak = noise + labels * 0.30
    strong = noise + labels * 0.45

    _, weak_low, weak_high = bootstrap_average_precision(
        labels, weak, n_boot=200, seed=1
    )
    _, strong_low, strong_high = bootstrap_average_precision(
        labels, strong, n_boot=200, seed=1
    )
    # The separate intervals overlap, which is the situation that makes the
    # unpaired comparison useless.
    assert strong_low < weak_high

    diff, low, _, wins = bootstrap_paired_difference(
        labels, weak, strong, n_boot=200, seed=1
    )
    assert diff > 0
    assert low > 0, "paired interval should exclude zero where unpaired cannot"
    assert wins > 0.95


def test_the_same_sequence_at_two_positions_is_two_sites(tmp_path):
    """Deduplication must not merge distinct loci that share a sequence.

    A 23nt sequence recurs across the genome. In FullGUIDEseq, 115,230
    sequence keys cover 775,499 rows sitting at entirely distinct positions,
    and keying on the alignment alone threw away three quarters of a million
    real sites. It also moved the published benchmark by 0.03, which is how
    the bug was caught.
    """
    from qcrispr.data import load_aligned_csvs

    site = "GACCCTGTCCACCCCACCTCAGG"
    path = _write_aligned(
        tmp_path / "repeats.csv",
        [
            _aligned_row(GUIDE_A, site, 0.0, chrom="chr1", start=1000),
            _aligned_row(GUIDE_A, site, 0.0, chrom="chr1", start=500000),
            _aligned_row(GUIDE_A, site, 0.0, chrom="chr7", start=1000),
        ],
    )

    stats: dict = {}
    records, _, _, _, _ = load_aligned_csvs(
        [path], "reads", threshold=0.0, dedupe=True, stats=stats
    )
    assert len(records) == 3
    assert stats["duplicates"] == 0


def test_the_same_position_with_two_alignments_is_two_rows(tmp_path):
    """One locus can be aligned to the guide in more than one way.

    Keying on position alone merged those readings, which is the other half of
    the same bug: 266,402 rows of FullGUIDEseq share a position with another
    row while describing a different alignment.
    """
    from qcrispr.data import load_aligned_csvs

    path = _write_aligned(
        tmp_path / "alignments.csv",
        [
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 0.0),
            # The same position read as a DNA bulge instead: the off-target
            # carries one extra base and the guide takes a gap, exactly as the
            # measured files encode it.
            _aligned_row(
                GUIDE_A,
                "GACCCTGTCCACCCCACCTCAAGG",
                0.0,
                aligned_guide="GACCCCCTCCACCCCGCCTC-NGG",
            ),
        ],
    )

    stats: dict = {}
    records, _, _, _, _ = load_aligned_csvs(
        [path], "reads", threshold=0.0, dedupe=True, stats=stats
    )
    assert len(records) == 2
    assert stats["duplicates"] == 0


def test_a_site_dropped_by_subsampling_is_not_redrawn_in_the_next_file(tmp_path):
    """Subsampling must see each site once, not once per file that lists it.

    With independent draws per file, a site in k files enters with probability
    1-(1-rate)^k instead of rate, so the negatives drift towards whatever
    several groups happened to report. GUIDEseq is entirely contained in
    FullGUIDEseq, so pooling those two is exactly this case.
    """
    from qcrispr.data import load_aligned_csvs

    site = "GACCCTGTCCACCCCACCTCAGG"
    first = _write_aligned(tmp_path / "a.csv", [_aligned_row(GUIDE_A, site, 0.0)])
    second = _write_aligned(tmp_path / "b.csv", [_aligned_row(GUIDE_A, site, 0.0)])

    stats: dict = {}
    records, _, _, _, _ = load_aligned_csvs(
        [first, second],
        "reads",
        threshold=0.0,
        negative_rate=0.0,
        dedupe=True,
        stats=stats,
    )
    assert records == []
    assert stats["duplicates"] == 1, "the second file re-drew a dropped site"


def test_a_positive_reading_survives_a_site_dropped_as_a_negative(tmp_path):
    """Remembering a dropped site must not discard later evidence of cutting.

    The first file reports no reads and subsampling drops the row. The second
    reports reads. Positives are never subsampled, so the site has to come
    back rather than stay suppressed by the earlier draw.
    """
    from qcrispr.data import load_aligned_csvs

    site = "GACCCTGTCCACCCCACCTCAGG"
    missed = _write_aligned(tmp_path / "a.csv", [_aligned_row(GUIDE_A, site, 0.0)])
    found = _write_aligned(tmp_path / "b.csv", [_aligned_row(GUIDE_A, site, 50.0)])

    records, labels, _, _, _ = load_aligned_csvs(
        [missed, found], "reads", threshold=0.0, negative_rate=0.0, dedupe=True
    )
    assert len(records) == 1
    assert labels.tolist() == [1]


def test_paired_difference_detects_harm_as_readily_as_gain():
    """Both tails, because the reporting bug came from testing only one.

    `qcrispr compare` labelled an interval lying entirely below zero as
    undecided, so the tool could not say an intervention made things worse.
    That error runs in the direction that flatters whatever is proposed, which
    is the direction worth a test.
    """
    from qcrispr.evaluate import bootstrap_paired_difference

    rng = np.random.default_rng(5)
    labels = (rng.random(4000) < 0.02).astype(np.int8)
    noise = rng.random(4000)
    weak = noise + labels * 0.30
    strong = noise + labels * 0.45

    gain, gain_low, _, gain_wins = bootstrap_paired_difference(
        labels, weak, strong, n_boot=200, seed=1
    )
    harm, _, harm_high, harm_wins = bootstrap_paired_difference(
        labels, strong, weak, n_boot=200, seed=1
    )
    assert gain > 0 and gain_low > 0 and gain_wins > 0.95
    assert harm < 0 and harm_high < 0 and harm_wins < 0.05
    assert harm == pytest.approx(-gain)


def test_a_smaller_alpha_widens_the_paired_interval():
    """Guards the multiplicity correction against being cosmetic.

    Eight configurations were compared against one baseline over this
    project's history and the best was then reported. A 95% interval read
    after that choice is not a 95% interval, so `compare --alpha` exists to
    compute the Bonferroni level. If alpha were ignored the correction would
    look applied while changing nothing, which is worse than not offering it.
    """
    from qcrispr.evaluate import bootstrap_paired_difference

    rng = np.random.default_rng(13)
    labels = (rng.random(6000) < 0.02).astype(np.int8)
    noise = rng.random(6000)
    weak = noise + labels * 0.30
    strong = noise + labels * 0.38

    point, wide_low, wide_high, _ = bootstrap_paired_difference(
        labels, weak, strong, n_boot=400, seed=2, alpha=0.05
    )
    corrected, tight_low, tight_high, _ = bootstrap_paired_difference(
        labels, weak, strong, n_boot=400, seed=2, alpha=0.05 / 6
    )
    # The point estimate is a property of the data, not of the level.
    assert corrected == pytest.approx(point)
    assert tight_low < wide_low
    assert tight_high > wide_high


# ------------------------------------------------------------ sequence encoding


def test_encoding_right_aligns_so_the_pam_does_not_move():
    """A bulge lengthens the alignment, and the PAM must not shift with it.

    PAM-proximal position is the strongest determinant of cutting, so a
    convolution has to see position 17 of a 23mer and of a 24mer as the same
    place. Left-aligning would offset every position by one whenever a bulge
    appears.
    """
    from qcrispr.deep import WINDOW, encode_pair

    short_g, short_t = encode_pair(
        "GTAACGGCAGACTTCTCCACNGG", "TTAACAGCAGACTTCTCAACAGG"
    )
    long_g, long_t = encode_pair(
        "GTA-ACGGCAGACTTCTCCACNGG", "GAACACGCCAGACTTCTCCACAGG"
    )
    assert short_g.size == long_g.size == WINDOW
    # Both PAMs end in GG, so the last two slots carry G regardless of length.
    assert short_g[-2:].tolist() == [2, 2]
    assert long_g[-2:].tolist() == [2, 2]
    # The 23mer is padded on the left, never on the right.
    assert short_g[0] == 5 and short_t[0] == 5
    assert long_g[0] != 5


def test_encoding_marks_a_gap_distinctly_from_a_base():
    from qcrispr.deep import encode_pair

    guide, target = encode_pair("ACG-T", "ACGAT")
    assert guide[-2] == 4, "a gap must not be encoded as any base"
    assert target[-2] == 0
    assert set(guide[-5:].tolist()) == {0, 1, 2, 4, 3}


def test_channels_are_one_hot_per_strand_plus_a_mismatch_flag():
    from qcrispr.deep import N_SYMBOLS, encode_pair, to_channels

    guide, target = encode_pair("ACGT", "ACTT")
    x = to_channels(guide[None], target[None])[0]
    # One guide symbol and one target symbol set at every position.
    assert np.allclose(x[:N_SYMBOLS].sum(axis=0), 1.0)
    assert np.allclose(x[N_SYMBOLS : 2 * N_SYMBOLS].sum(axis=0), 1.0)
    # Exactly one mismatch, at the third of the four real positions.
    assert x[-1].sum() == 1.0
    assert x[-1, -2] == 1.0


def test_the_sequence_loader_agrees_with_the_tabular_loader_on_row_counts(tmp_path):
    """The two loaders must not drift apart on deduplication.

    deep.load_pairs reimplements the dedup key, the max-label rule and the
    order of the subsampling draw. Each of those has been wrong here once. If
    the two loaders disagree, the sequence model and the tree model are being
    trained on different data while the README claims otherwise.
    """
    from qcrispr.data import load_aligned_csvs
    from qcrispr.deep import load_pairs

    site = "GACCCTGTCCACCCCACCTCAGG"
    other = "GACCCTGTCCACCCCACCTCTGG"
    first = _write_aligned(
        tmp_path / "a.csv",
        [
            _aligned_row(GUIDE_A, site, 0.0, chrom="chr1", start=1000),
            _aligned_row(GUIDE_A, site, 0.0, chrom="chr7", start=2000),
            _aligned_row(GUIDE_A, other, 40.0, chrom="chr1", start=3000),
        ],
    )
    second = _write_aligned(
        tmp_path / "b.csv",
        [
            # Exact repeat of a row in the first file.
            _aligned_row(GUIDE_A, site, 0.0, chrom="chr1", start=1000),
            _aligned_row(GUIDE_B, "AAACATAAAGCATAGACTGCAAA", 7.0),
        ],
    )

    for rate in (1.0, 0.0):
        tabular = load_aligned_csvs(
            [first, second], "reads", threshold=0.0, negative_rate=rate, dedupe=True
        )
        guides, _, labels, _, names, _ = load_pairs(
            [first, second], "reads", threshold=0.0, negative_rate=rate, dedupe=True
        )
        assert guides.shape[0] == len(tabular[0]), f"row counts differ at rate {rate}"
        assert labels.tolist() == tabular[1].tolist()
        assert len(names) == 2


# ------------------------------------------------------- ranking surrogate math


def test_batch_positive_probability_matches_the_closed_form():
    """The number that justified stratified sampling, pinned.

    Cellular training is 2,467 positives in 5,620,919 rows, so a batch of
    1024 contains one about 36% of the time and two thirds of steps carry no
    positive signal. Stage one is 1:21 and does not have this problem, which
    is why only stage two was changed.
    """
    from qcrispr.deep import batch_positive_probability

    assert batch_positive_probability(5_620_919, 2_467, 1024) == pytest.approx(
        1.0 - (1.0 - 2_467 / 5_620_919) ** 1024
    )
    assert batch_positive_probability(5_620_919, 2_467, 1024) == pytest.approx(
        0.362, abs=0.001
    )
    # Stage one's imbalance is mild enough that every batch has positives.
    assert batch_positive_probability(1_459_214, 67_805, 1024) > 0.999
    # Degenerate inputs must not divide by zero.
    assert batch_positive_probability(0, 0, 32) == 0.0
    assert batch_positive_probability(100, 100, 1) == pytest.approx(1.0)


def test_pairwise_ranking_loss_is_logistic_on_score_differences():
    torch = pytest.importorskip("torch")
    from qcrispr.deep import pairwise_ranking_loss

    # All scores tied: every pair contributes softplus(0) = log 2.
    tied = pairwise_ranking_loss(torch.zeros(7), 3)
    assert float(tied) == pytest.approx(float(np.log(2.0)), abs=1e-6)

    # A correct ranking with a wide margin costs almost nothing; inverting it
    # costs the margin itself.
    scores = torch.tensor([5.0, 5.0, 5.0, -5.0, -5.0, -5.0, -5.0])
    assert float(pairwise_ranking_loss(scores, 3)) < 1e-3
    assert float(pairwise_ranking_loss(-scores, 3)) == pytest.approx(10.0, abs=1e-3)


def test_hard_negative_mining_concentrates_on_negatives_that_outrank():
    """Why mining exists: AP is damaged only by negatives ranked above.

    AP = (1/P) * sum of precision at each positive's rank, so a negative
    scoring below every positive costs nothing. Averaging over all pairs
    dilutes the one that matters, which is the difference between an AUC
    surrogate and an AP surrogate.
    """
    torch = pytest.importorskip("torch")
    from qcrispr.deep import pairwise_ranking_loss

    # One positive at 1.0; three harmless negatives and one that outranks it.
    scores = torch.tensor([1.0, 0.0, 0.1, 0.2, 9.0])
    all_pairs = float(pairwise_ranking_loss(scores, 1, hard_negatives=0))
    hardest = float(pairwise_ranking_loss(scores, 1, hard_negatives=1))
    assert hardest > all_pairs
    assert hardest == pytest.approx(8.0, abs=1e-3)
    # Asking for more negatives than exist is the plain surrogate, not an error.
    assert pairwise_ranking_loss(scores, 1, hard_negatives=99) == pytest.approx(
        all_pairs
    )


def test_ranking_loss_gradients_push_the_two_classes_apart():
    torch = pytest.importorskip("torch")
    from qcrispr.deep import pairwise_ranking_loss

    scores = torch.zeros(7, requires_grad=True)
    pairwise_ranking_loss(scores, 3).backward()
    assert bool((scores.grad[:3] < 0).all()), "positives should be pushed up"
    assert bool((scores.grad[3:] > 0).all()), "negatives should be pushed down"


def test_stratified_batches_hold_the_requested_composition():
    from qcrispr.deep import stratified_batches

    labels = np.zeros(10_000, dtype=np.int8)
    labels[:37] = 1  # fewer positives than one batch asks for
    rng = np.random.default_rng(0)
    batches = list(stratified_batches(labels, 8, 64, rng, steps=4))
    assert len(batches) == 4
    for index in batches:
        assert index.size == 72
        assert labels[index][:8].sum() == 8
        assert labels[index][8:].sum() == 0
    # Negatives are drawn without replacement inside a batch.
    for index in batches:
        assert np.unique(index[8:]).size == 64


def test_the_pair_cache_refuses_to_load_when_inputs_change(tmp_path):
    """A cache keyed loosely is worse than no cache.

    Changing the negative rate, the threshold or the exclusion set changes
    what load_pairs returns. If the cache served stale arrays the run would
    train on data that does not match what it reports, which has happened in
    this project once already and cost a retracted result.
    """
    from qcrispr.deep import cache_signature, load_pairs_cached

    path = _write_aligned(
        tmp_path / "a.csv",
        [
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 40.0, start=1000),
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCTGG", 0.0, start=2000),
            _aligned_row(GUIDE_B, "AAACATAAAGCATAGACTGCAAA", 0.0, start=3000),
        ],
    )
    base = dict(
        paths=[path],
        label_column="reads",
        threshold=0.0,
        negative_rate=1.0,
        seed=0,
        exclude_guides=None,
        dedupe=True,
    )
    signature = cache_signature(**base)

    # Every input that matters must move the signature.
    assert cache_signature(**{**base, "negative_rate": 0.5}) != signature
    assert cache_signature(**{**base, "threshold": 100.0}) != signature
    assert cache_signature(**{**base, "exclude_guides": {GUIDE_B}}) != signature
    assert cache_signature(**{**base, "dedupe": False}) != signature
    assert cache_signature(**{**base, "seed": 1}) != signature
    # And an identical call must not.
    assert cache_signature(**base) == signature

    cache = tmp_path / "pairs.npz"
    first = load_pairs_cached(cache, log=lambda *a: None, **base)
    assert cache.exists()
    second = load_pairs_cached(cache, log=lambda *a: None, **base)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[2], second[2])
    assert first[4] == second[4]

    # A changed exclusion set must bypass the cache, not reuse it.
    excluded = load_pairs_cached(
        cache, log=lambda *a: None, **{**base, "exclude_guides": {GUIDE_B}}
    )
    assert excluded[0].shape[0] == 2, "cache served rows for an excluded guide"


def test_both_loaders_agree_on_row_identity(tmp_path):
    """The join key that makes cross-pipeline comparison possible at all.

    The tabular loader drops alignments whose gap lands inside the PAM; the
    sequence loader keeps them. So the two row sets differ and any comparison
    or ensemble between the pipelines must intersect on identity rather than
    assume the orders line up. Row mismatch has invalidated three comparisons
    in this project already, including one on the benchmark itself.
    """
    from qcrispr.data import load_aligned_csvs
    from qcrispr.deep import load_pairs, row_key

    rows = [
        _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 40.0, chrom="chr1", start=1000),
        _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCTGG", 0.0, chrom="chr7", start=2000),
        _aligned_row(GUIDE_B, "AAACATAAAGCATAGACTGCAAA", 9.0, chrom="chr3", start=3000),
    ]
    path = _write_aligned(tmp_path / "a.csv", rows)

    tab_stats: dict = {}
    load_aligned_csvs([path], "reads", threshold=0.0, dedupe=True, stats=tab_stats)
    seq_stats: dict = {}
    load_pairs([path], "reads", threshold=0.0, dedupe=True, stats=seq_stats)

    assert tab_stats["row_keys"].size == 3
    assert np.array_equal(tab_stats["row_keys"], seq_stats["row_keys"])
    # Distinct rows must get distinct keys.
    assert np.unique(tab_stats["row_keys"]).size == 3

    # The key is deterministic across calls, not salted per process.
    repeat: dict = {}
    load_pairs([path], "reads", threshold=0.0, dedupe=True, stats=repeat)
    assert np.array_equal(repeat["row_keys"], seq_stats["row_keys"])

    # Every identity field must move the key.
    base = {
        "sgRNA": GUIDE_A,
        "chrom": "chr1",
        "Align.chromStart": "1000",
        "Align.strand": "+",
        "Align.sgRNA": GUIDE_A,
        "Align.off-target": "GACCCTGTCCACCCCACCTCAGG",
    }
    reference = row_key(base)
    for field in base:
        altered = dict(base)
        altered[field] = altered[field] + "X"
        assert row_key(altered) != reference, f"{field} does not affect the key"


def test_the_cache_returns_row_keys_on_a_hit(tmp_path):
    """A cache hit must populate stats as fully as a cache miss.

    Row keys were added after the cache existed, so a stale cache would have
    returned no keys at all and any join built on them would have silently
    matched nothing. The signature carries a format tag for exactly this.
    """
    from qcrispr.deep import load_pairs_cached

    path = _write_aligned(
        tmp_path / "a.csv",
        [
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 40.0, start=1000),
            _aligned_row(GUIDE_B, "AAACATAAAGCATAGACTGCAAA", 0.0, start=2000),
        ],
    )
    cache = tmp_path / "pairs.npz"
    kwargs = dict(
        paths=[path], label_column="reads", threshold=0.0, negative_rate=1.0,
        seed=0, exclude_guides=None, dedupe=True, log=lambda *a: None,
    )

    miss_stats: dict = {}
    load_pairs_cached(cache, stats=miss_stats, **kwargs)
    hit_stats: dict = {}
    load_pairs_cached(cache, stats=hit_stats, **kwargs)

    assert "row_keys" in hit_stats, "a cache hit returned no row keys"
    assert np.array_equal(hit_stats["row_keys"], miss_stats["row_keys"])
    assert hit_stats["guides"] == miss_stats["guides"] == 2
    assert hit_stats["row_keys"].size == 2


def test_the_cache_carries_new_stats_fields_without_a_code_change(tmp_path):
    """The cache enumerated fields by name and dropped new ones three times.

    Row keys, then guide counts, then raw read values: each was added to
    load_pairs' stats and silently absent on a cache hit, because the cache
    wrote a hard-coded list. The third time cost a failed training run. The
    payload is now written from the stats dict itself, so this test fails if
    anyone goes back to enumerating.
    """
    from qcrispr.deep import load_pairs_cached

    path = _write_aligned(
        tmp_path / "a.csv",
        [
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCAGG", 2000.0, start=1000),
            _aligned_row(GUIDE_A, "GACCCTGTCCACCCCACCTCTGG", 0.0, start=2000),
        ],
    )
    cache = tmp_path / "pairs.npz"
    kwargs = dict(
        paths=[path], label_column="reads", threshold=0.0, negative_rate=1.0,
        seed=0, exclude_guides=None, dedupe=True, log=lambda *a: None,
    )

    miss: dict = {}
    load_pairs_cached(cache, stats=miss, **kwargs)
    hit: dict = {}
    load_pairs_cached(cache, stats=hit, **kwargs)

    assert sorted(miss) == sorted(hit), "a cache hit lost a stats field"
    for key in miss:
        a, b = miss[key], hit[key]
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b), f"{key} differs across the cache"
        else:
            assert a == b, f"{key} differs across the cache"
    # The field that broke it: graded supervision needs read magnitudes.
    assert np.array_equal(hit["values"], np.array([2000.0, 0.0]))
