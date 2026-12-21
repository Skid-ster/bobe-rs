//! Corpus tests over real Bob `.pipe` files.
//!
//! Eight scripts from the upstream repository (`github.com/Bndrwe/bob`, `main`)
//! live under `tests/corpus/` with their upstream paths; URLs, sizes and
//! sha256 sums are recorded in `tests/corpus/MANIFEST.md`. Every file must
//! parse. Evaluation is asserted where the needed builtins exist; where a
//! builtin is missing the table records the reason and the test checks that
//! exact reason, so a skip can never silently rot into a pass.

use std::path::PathBuf;

use bobe_rs::{eval, lexer, parser};

#[derive(Clone, Copy)]
enum Expected {
    /// Parses and evaluates to at least one part.
    EvalOk,
    /// Parses; evaluation fails with this recorded reason (e.g. a depth guard).
    EvalErr(&'static str),
    /// Parses; evaluation is skipped because bobeRS lacks this exact builtin.
    #[allow(dead_code)] // kept so a future corpus file can record a skip
    EvalSkip(&'static str),
    /// Parsing fails with this recorded message.
    ParseErr(&'static str),
}

/// Upstream path, expectation. Keep in sync with `tests/corpus/MANIFEST.md`.
const CORPUS: &[(&str, Expected)] = &[
    // T1: variables, pipe chains, named args, bare words, axis= and z0=.
    ("bench/tasks/pipe_tee.pipe", Expected::EvalOk),
    // T1: positional segs and alias kwargs; cone, torus, at= on primitives.
    ("bench/cases/76_positional_segs.pipe", Expected::EvalOk),
    // T1: many primitives, materials, lights, camera, world, render.
    // Evaluable now that `bevel` exists (top_rim and all on convex boxes).
    ("examples/threejs_scene.pipe", Expected::EvalOk),
    // T2: multi-for comprehension as an argument; add(at=).
    ("bench/cases/20_nested_comprehension.pipe", Expected::EvalOk),
    // T2: a default that uses an earlier parameter - fully evaluable here.
    ("bench/cases/83_default_uses_param.pipe", Expected::EvalOk),
    // T2: recursive defs, comprehensions with tuple-carrying elements,
    // indexing, ternaries, spline/resample/tube, join (a plain merge), inst.
    ("examples/tree.pipe", Expected::EvalOk),
    // T2 depth guard: 300 nested parentheses are refused at parse time.
    ("bench/cases/54_expr_deep_parens.pipe", Expected::ParseErr("recursion too deep")),
    // T2 depth guard: parses, then the 1000-deep evaluation guard fires.
    ("bench/cases/55_expr_deep_chain.pipe", Expected::EvalErr("recursion too deep")),
];

fn corpus_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("corpus").join(rel)
}

#[test]
fn upstream_corpus_parses_and_evaluates_as_recorded() {
    for (rel, expected) in CORPUS {
        let source = std::fs::read_to_string(corpus_path(rel))
            .unwrap_or_else(|error| panic!("{rel}: {error} (see tests/corpus/MANIFEST.md)"));
        let tokens = lexer::tokenize(&source)
            .unwrap_or_else(|error| panic!("{rel} does not lex: {error}"));
        let parsed = parser::parse_program(&tokens);

        if let Expected::ParseErr(needle) = expected {
            match parsed {
                Ok(_) => panic!("{rel}: expected a parse error containing {needle:?}"),
                Err(error) => assert!(
                    error.to_string().contains(needle),
                    "{rel}: expected a parse error containing {needle:?}, got: {error}"
                ),
            }
            continue;
        }

        let program = parsed.unwrap_or_else(|error| panic!("{rel} does not parse: {error}"));
        match expected {
            Expected::EvalOk => {
                let output = eval::eval(&program)
                    .unwrap_or_else(|error| panic!("{rel} does not evaluate: {error}"));
                assert!(!output.parts.is_empty(), "{rel}: evaluated to no parts");
            }
            Expected::EvalErr(needle) => {
                let error = eval::eval(&program)
                    .err()
                    .unwrap_or_else(|| panic!("{rel}: expected an eval error containing {needle:?}"));
                assert!(
                    error.to_string().contains(needle),
                    "{rel}: expected an eval error containing {needle:?}, got: {error}"
                );
            }
            Expected::EvalSkip(needle) => match eval::eval(&program) {
                Ok(_) => panic!(
                    "{rel}: recorded as skipped for {needle:?} but it now evaluates - update the table"
                ),
                Err(error) => assert!(
                    error.to_string().contains(needle),
                    "{rel}: expected the recorded skip reason {needle:?}, got: {error}"
                ),
            },
            Expected::ParseErr(_) => unreachable!("handled above"),
        }
    }
}

#[test]
fn every_corpus_file_is_listed_once() {
    let mut seen = Vec::new();
    for (rel, _) in CORPUS {
        assert!(corpus_path(rel).is_file(), "{rel} is missing from tests/corpus");
        assert!(!seen.contains(rel), "{rel} is listed twice");
        seen.push(*rel);
    }
}
