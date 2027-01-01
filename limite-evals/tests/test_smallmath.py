"""The `smallmath` suite: pinned dataset, recovered prompt, fixed grader, and per-level/overall aggregation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download

from limite_evals import (
    aggregate,
    collect,
    compare,
    evaluation_inputs,
    profiles,
    report,
    rescore,
    suites,
    tasksets,
    templates,
)
from limite_evals.checkpoint import ProblemIdentity, SampleJournal, TaskContract, text_sha256
from limite_evals.runner import _record
from limite_evals_core import protocols
from limite_evals_core.ladder import score as ladder_score
from limite_evals_core.published import VENDOR_ROOT
from limite_evals_core.schema import (
    SCORER_VERSION,
    Fingerprint,
    Pins,
    RunManifest,
    SampleResult,
    Sampling,
)

SMALLMATH_PARQUET_SHA256 = "507cbe2532a985a96e16c55cfd9e0eba465b6bd0b01a66d54cea276b4872e2ea"
SMALLMATH_COLUMNS = (
    "answer",
    "diagram_handling",
    "difficulty_risk",
    "level",
    "original_answer",
    "original_problem",
    "problem",
    "problem_idx",
    "problem_type",
    "solution_url",
    "source",
    "source_competition",
    "source_problem",
    "source_round",
    "source_url",
    "source_year",
    "stable_id",
    "transformation",
)


def test_smallmath_is_a_separate_suite_with_six_level_tasksets() -> None:
    specs = suites.resolve("smallmath")
    assert tuple(spec.name for spec in specs) == suites.SMALLMATH_LEVEL_NAMES
    assert tuple(spec.name for spec in specs) == (
        "smallmath-l1",
        "smallmath-l2",
        "smallmath-l3",
        "smallmath-l4",
        "smallmath-l5",
        "smallmath-l6",
    )
    # Does not alter math-extended.
    assert "smallmath" not in {spec.name for spec in suites.resolve("math-extended")}
    assert not any(spec.name.startswith("smallmath") for spec in suites.resolve("math-extended"))


def test_smallmath_specs_pin_dataset_prompt_group_size_licence_and_caveat() -> None:
    for level, spec in enumerate(suites.resolve("smallmath"), start=1):
        assert spec.dataset == "MathArena/smallmath"
        assert spec.split == "train"
        assert spec.revision == "bac2249b870933b3719bb3cc8b947458afbfe0d9"
        assert spec.group_size == 2
        assert spec.row_filter == ("level", level)
        assert spec.instruction == "Solve the following problem. Put your answer in \\boxed{}.\n\n"
        assert spec.instruction_position == "prepend"
        assert spec.prompt_revision == suites.SMALLMATH_PROMPT_REVISION
        assert spec.answer_format == "boxed"
        assert spec.licence == "cc-by-nc-sa-4.0"
        assert spec.caveat is not None
        assert "not confirmed by MathArena" in spec.caveat
        assert spec.metrics == suites.SMALLMATH_METRICS
        assert spec.metrics.pass_at_k == (1, 2)


def test_smallmath_renders_under_chat_and_base_kshot_without_perturbing_math_extended() -> None:
    math500_digest = templates.resolve(
        taskset="math500", template=templates.for_profile("base-kshot", "math500")
    ).sha256()
    for spec in suites.resolve("smallmath"):
        assert profiles.EXEMPLAR_SETS[spec.name] == "math"
        assert templates.for_profile("chat", spec.name) == templates.ARTIFACT
        rendering = templates.resolve(
            taskset=spec.name, template=templates.for_profile("base-kshot", spec.name)
        )
        assert rendering.sha256() == math500_digest


def test_smallmath_exact_grader_fixes_zero_bug_and_handles_integer_edge_cases() -> None:
    """Empirical regression: a11194deff misgrades gold='0' as False due to 0/0 NaN."""
    older = protocols.exact_grader("aime26", VENDOR_ROOT)
    current = protocols.exact_grader("smallmath-l1", VENDOR_ROOT)

    # Evidence of the bug in the older pinned MathArena grader (kept frozen for math-extended).
    assert older.grade("\\boxed{0}", "0") is False
    # Fixed in eth-sri/matharena@d98156fa67 used for SmallMath.
    assert current.grade("\\boxed{0}", "0") is True
    assert current.grade("<think>check 0</think>\n\\boxed{0}", "0") is True
    assert current.grade("\\boxed{-69}", "-69") is True
    assert current.grade("\\boxed{18446726906029374051}", "18446726906029374051") is True
    assert current.grade("\\boxed{1}", "0") is False
    # Non-strict fallback inferred from MathArena/smallmath_outputs: unboxed bold integer
    # passes exact while failing boxed reference.
    assert current.grade("Therefore the answer is **175**", "175") is True
    assert ladder_score("Therefore the answer is **175**", "175").strict is False


def test_pinned_smallmath_dataset_cardinality_levels_and_self_grading() -> None:
    """Verify bytes, 6x100 level split, integer golds, and 600/600 self-grading when online."""
    spec_l1 = suites.taskset("smallmath", "smallmath-l1")
    try:
        parquet = Path(
            hf_hub_download(
                repo_id=spec_l1.dataset,
                filename="data/train-00000-of-00001.parquet",
                repo_type="dataset",
                revision=spec_l1.revision,
                token=os.environ.get("HF_TOKEN") or None,
            )
        )
        per_level = {spec.name: tasksets.load_raw_rows(spec) for spec in suites.resolve("smallmath")}
    except Exception as exc:  # noqa: BLE001 - offline parity is an explicit skip
        pytest.skip(f"SmallMath not available at the pinned revision: {exc}")

    assert hashlib.sha256(parquet.read_bytes()).hexdigest() == SMALLMATH_PARQUET_SHA256
    assert sum(len(rows) for rows in per_level.values()) == 600
    exact = protocols.exact_grader("smallmath-l1", VENDOR_ROOT)
    for level, spec in enumerate(suites.resolve("smallmath"), start=1):
        rows = per_level[spec.name]
        assert len(rows) == 100
        assert {tuple(sorted(row)) for row in rows} == {SMALLMATH_COLUMNS}
        assert {row["level"] for row in rows} == {level}
        for row in rows:
            gold = str(row["answer"]).strip()
            assert str(int(gold)) == gold
            completion = f"So the answer is \\boxed{{{gold}}}."
            assert exact.grade(completion, gold) is True
            assert ladder_score(completion, gold).strict is True


def _sample(task: str, problem_index: int, rollout_index: int, gold: str, completion: str) -> SampleResult:
    spec = suites.taskset("smallmath", task)
    bindings = tasksets.taskset_protocols(spec)
    scored = protocols.score(completion, gold, bindings)
    ladder = ladder_score(completion, gold, answer_format=spec.answer_format)
    return SampleResult(
        task=task,
        problem_index=problem_index,
        rollout_index=rollout_index,
        gold=gold,
        completion=completion,
        finish_reason="stop",
        stop_reason=None,
        template_sha256="t" * 64,
        truncated=False,
        protocols={name: _record(result) for name, result in scored.items()},
        metrics={name: float(result.correct) for name, result in scored.items() if result.correct is not None},
        strict=ladder.strict,
        lenient=ladder.lenient,
        permissive=ladder.permissive,
        format_ok=ladder.format_ok,
        scorer_version=SCORER_VERSION,
        strict_answer=ladder.strict_answer,
        lenient_answer=ladder.lenient_answer,
        completion_tokens=64,
    )


def _manifest(run_id: str, specs: tuple[suites.TasksetSpec, ...]) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        created_at="2026-12-31T00:00:00+00:00",
        checkpoint="paradigma-inc/limite-1b-violetto",
        stage="posttrain",
        profile="chat",
        suite="smallmath",
        generation_budget_policy="native-max",
        truncation_policy="score",
        relaxation_bases=",".join(f"{spec.name}=exact" for spec in sorted(specs, key=lambda s: s.name)),
        sampling=Sampling(
            temperature=0.6,
            top_p=0.95,
            max_tokens=126976,
            seed=0,
            skip_special_tokens=True,
        ),
        pins=Pins(
            verifiers="v",
            research_environments="r",
            math_verify="m",
            dataset_revision=",".join(
                f"{spec.name}={spec.revision}" for spec in sorted(specs, key=lambda s: s.name)
            ),
            task_prompt_revision=",".join(
                f"{spec.name}={spec.prompt_revision}" for spec in sorted(specs, key=lambda s: s.name)
            ),
        ),
        fingerprint=Fingerprint(
            architecture="LimiteForCausalLM",
            artifact_sha256="a" * 64,
            template_sha256="t" * 64,
            max_model_len=131072,
            dtype="bfloat16",
            vllm_version="0.28.0",
            eos_token_ids=[151643],
        ),
    )


def _six_level_samples(correct_levels: set[int]) -> list[SampleResult]:
    samples: list[SampleResult] = []
    for level in range(1, 7):
        task = f"smallmath-l{level}"
        gold = "0" if level == 1 else str(level * 10)
        for problem_index in range(2):
            for rollout_index in range(2):
                completion = (
                    f"<think>ok</think>\n\\boxed{{{gold}}}"
                    if level in correct_levels
                    else "<think>nope</think>\n\\boxed{999999}"
                )
                samples.append(_sample(task, problem_index, rollout_index, gold, completion))
    return samples


def test_smallmath_aggregation_reporting_validation_collect_compare_and_rescore(tmp_path: Path) -> None:
    specs = suites.resolve("smallmath")
    metric_sets = {spec.name: suites.SMALLMATH_METRICS for spec in specs}
    answer_formats = {spec.name: spec.answer_format for spec in specs}

    samples_a = _six_level_samples({1, 2, 3, 4})  # 4/6 levels right -> 66.7% overall
    manifest_a = _manifest("smallmath-run-a", specs)
    summary_a = aggregate.summarize(
        manifest_a, samples_a, metric_sets=metric_sets, answer_formats=answer_formats, resamples=50
    )

    assert [task.task for task in summary_a.tasks] == list(suites.SMALLMATH_LEVEL_NAMES)
    assert [task.task for task in summary_a.composites] == ["smallmath"]
    overall = summary_a.composites[0]
    assert overall.task == "smallmath"
    assert overall.problems == 12
    assert overall.group_size == 2
    assert overall.metrics["exact"].value == pytest.approx(4 / 6)
    assert overall.metrics["reference"].value == pytest.approx(4 / 6)
    assert overall.metrics["pass@1"].value == pytest.approx(4 / 6)
    assert overall.metrics["pass@2"].value == pytest.approx(4 / 6)
    assert overall.metrics["pass^2"].value == pytest.approx(4 / 6)
    assert "smallmath=" not in summary_a.manifest.pass_at_k

    # Partial suite (only level 6) must NOT synthesize an overall smallmath summary.
    partial_specs = (suites.taskset("smallmath", "smallmath-l6"),)
    partial_summary = aggregate.summarize(
        _manifest("smallmath-partial", partial_specs),
        [sample for sample in samples_a if sample.task == "smallmath-l6"],
        metric_sets={"smallmath-l6": suites.SMALLMATH_METRICS},
        answer_formats={"smallmath-l6": "boxed"},
        resamples=20,
    )
    assert [task.task for task in partial_summary.tasks] == ["smallmath-l6"]
    assert partial_summary.composites == []

    # Journal contract validation accepts the 6 base tasks + derived overall task.
    journal_dir = report.reserve("smallmath-run-a", root=tmp_path)
    contract = {
        "manifest": evaluation_inputs.manifest_identity(manifest_a),
        "tasksets": {
            spec.name: {"metric_set": suites.SMALLMATH_METRICS.model_dump(mode="json")}
            for spec in specs
        },
    }
    tasks_contract = [
        TaskContract(
            name=spec.name,
            group_size=2,
            template_sha256="t" * 64,
            problems=[
                ProblemIdentity(gold_sha256=text_sha256("0" if level == 1 else str(level * 10))),
                ProblemIdentity(gold_sha256=text_sha256("0" if level == 1 else str(level * 10))),
            ],
        )
        for level, spec in enumerate(specs, start=1)
    ]
    with SampleJournal.create(journal_dir, contract=contract, tasks=tasks_contract) as journal:
        journal.record_fingerprint("t" * 64, manifest_a.fingerprint)
        for sample in samples_a:
            journal.append(sample)
        evaluation_inputs.validate_summary_manifest(summary_a, journal.metadata)

    run_a_dir = report.write_run(summary_a, samples_a, root=tmp_path, persist_samples=False)
    status = json.loads((run_a_dir / "status.json").read_text())
    assert status["complete"] is True
    assert status["completed"] == list(suites.SMALLMATH_LEVEL_NAMES)

    markdown = (run_a_dir / "reports" / "summary.md").read_text()
    assert "## smallmath\n" in markdown
    assert "## smallmath-l6\n" in markdown
    assert "Licence `cc-by-nc-sa-4.0`" in markdown
    assert "not confirmed by MathArena" in markdown

    # Second run for compare + collect.
    samples_b = _six_level_samples({1, 2})  # 2/6 levels right -> 33.3% overall
    manifest_b = _manifest("smallmath-run-b", specs)
    summary_b = aggregate.summarize(
        manifest_b, samples_b, metric_sets=metric_sets, answer_formats=answer_formats, resamples=50
    )
    run_b_dir = report.write_run(summary_b, samples_b, root=tmp_path)

    index = collect.collect(tmp_path)
    indexed_tasks = {task["taskset"] for task in index["runs"][0]["tasksets"]}
    assert indexed_tasks == {*suites.SMALLMATH_LEVEL_NAMES, "smallmath"}

    comparison = compare.compare_runs(run_a_dir, run_b_dir)
    assert "smallmath" in comparison["tasks"]
    assert comparison["tasks"]["smallmath"]["exact"]["delta"]["value"] == pytest.approx(2 / 6)
    assert comparison["efficiency"]["smallmath"]["a"]["rollouts"] == 24
    assert compare.termination(compare.load(run_a_dir), task="smallmath")["rollouts"] == 24

    first_half = aggregate.summarize(
        _manifest("smallmath-split-1", specs[:3]),
        [sample for sample in samples_a if sample.task in suites.SMALLMATH_LEVEL_NAMES[:3]],
        metric_sets={spec.name: suites.SMALLMATH_METRICS for spec in specs[:3]},
        answer_formats={spec.name: spec.answer_format for spec in specs[:3]},
        resamples=20,
    )
    second_half = aggregate.summarize(
        _manifest("smallmath-split-2", specs[3:]),
        [sample for sample in samples_a if sample.task in suites.SMALLMATH_LEVEL_NAMES[3:]],
        metric_sets={spec.name: suites.SMALLMATH_METRICS for spec in specs[3:]},
        answer_formats={spec.name: spec.answer_format for spec in specs[3:]},
        resamples=20,
    )
    merged = collect.merge_summaries([first_half, second_half])
    assert merged.manifest.comparable_with(summary_a.manifest) == []

    # Rescore rebuilds all 6 levels and overall smallmath cleanly.
    rescored_dir = tmp_path / "smallmath-run-a-rescore"
    rescored = rescore.rescore_run(run_a_dir, rescored_dir, workers=1)
    assert [task.task for task in rescored.tasks] == list(suites.SMALLMATH_LEVEL_NAMES)
    assert [task.task for task in rescored.composites] == ["smallmath"]
    assert rescored.composites[0].metrics["exact"].value == pytest.approx(4 / 6)


def test_smallmath_compare_pairs_by_member_and_problem_index_without_cross_level_shift(
    tmp_path: Path,
) -> None:
    specs = suites.resolve("smallmath")
    metric_sets = {spec.name: suites.SMALLMATH_METRICS for spec in specs}
    answer_formats = {spec.name: spec.answer_format for spec in specs}

    samples_full = _six_level_samples({1, 2, 3, 4})
    samples_subset = [
        sample for sample in samples_full if not (sample.task == "smallmath-l1" and sample.problem_index == 1)
    ]
    run_full = report.write_run(
        aggregate.summarize(
            _manifest("smallmath-full", specs),
            samples_full,
            metric_sets=metric_sets,
            answer_formats=answer_formats,
            resamples=20,
        ),
        samples_full,
        root=tmp_path,
    )
    run_subset = report.write_run(
        aggregate.summarize(
            _manifest("smallmath-subset", specs),
            samples_subset,
            metric_sets=metric_sets,
            answer_formats=answer_formats,
            resamples=20,
        ),
        samples_subset,
        root=tmp_path,
    )

    loaded_full = compare.load(run_full)
    loaded_subset = compare.load(run_subset)
    paired = compare.compare(loaded_full, loaded_subset, "smallmath", "exact")
    assert paired["problems"] == 11
    assert paired["delta"]["value"] == pytest.approx(0.0)


def test_composite_tasks_rejects_heterogeneous_member_contracts() -> None:
    specs = suites.resolve("smallmath")
    samples = _six_level_samples({1})
    manifest = _manifest("smallmath-bad", specs)
    bad_metrics = {spec.name: suites.SMALLMATH_METRICS for spec in specs}
    bad_metrics["smallmath-l6"] = suites.SMALLMATH_METRICS.model_copy(update={"pass_at_k": (1,)})
    with pytest.raises(ValueError, match="disagree on metric_set"):
        aggregate.summarize(
            manifest,
            samples,
            metric_sets=bad_metrics,
            answer_formats={spec.name: "boxed" for spec in specs},
            resamples=10,
        )

    bad_formats = {spec.name: "boxed" for spec in specs}
    bad_formats["smallmath-l6"] = "numeric"
    with pytest.raises(ValueError, match="disagree on answer_format"):
        aggregate.summarize(
            manifest,
            samples,
            metric_sets={spec.name: suites.SMALLMATH_METRICS for spec in specs},
            answer_formats=bad_formats,
            resamples=10,
        )
