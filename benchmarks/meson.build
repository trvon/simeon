microbench_exe = executable('simeon_microbench',
  'microbench.cpp',
  dependencies: simeon_dep,
  install: false,
)

accuracy_exe = executable('simeon_accuracy_bench',
  'accuracy_bench.cpp',
  dependencies: simeon_dep,
  install: false,
)

pq_query_exe = executable('simeon_pq_query_bench',
  'pq_query_bench.cpp',
  dependencies: simeon_dep,
  install: false,
)

# Isolated SAB-smooth profile harness. Builds one Bm25Index with
# SubwordAwareBackoff/γ=5 and runs N repeats of the query loop, so
# `xctrace record --launch` / `sample` see a single busy phase.
profile_sab_exe = executable('simeon_profile_sab_smooth',
  'profile_sab_smooth.cpp',
  dependencies: simeon_dep,
  install: false,
)

profile_fragment_geometry_exe = executable('simeon_profile_fragment_geometry',
  'profile_fragment_geometry.cpp',
  dependencies: simeon_dep,
  install: false,
)

aho_corasick_exe = executable('simeon_aho_corasick_bench',
  'aho_corasick_bench.cpp',
  dependencies: simeon_dep,
  install: false,
)

text_rank_exe = executable('simeon_text_rank_bench',
  'text_rank_bench.cpp',
  dependencies: simeon_dep,
  install: false,
)

# Construction-cost benchmark for PMI concept mining. Reports allocations,
# elapsed time, RSS, concept count, and a deterministic score-output digest.
concept_mining_bench_exe = executable('simeon_concept_mining_bench',
  'concept_mining_bench.cpp',
  dependencies: simeon_dep,
  install: false,
)

# TSAN supplies strong global new/delete interceptors, so the allocation probe's
# process-local replacements cannot coexist with a thread-sanitized link.
if not get_option('b_sanitize').contains('thread')
  concept_mining_alloc_bench_exe = executable('simeon_concept_mining_alloc_bench',
    'concept_mining_bench.cpp',
    dependencies: simeon_dep,
    cpp_args: ['-DSIMEON_TRACK_ALLOCATIONS=1'],
    install: false,
  )
endif

if host_machine.system() in ['darwin', 'linux']
  concept_mining_rss_bench_exe = executable('simeon_concept_mining_rss_bench',
    'concept_mining_bench.cpp',
    dependencies: [simeon_dep, dependency('threads')],
    cpp_args: ['-DSIMEON_SAMPLE_RSS=1'],
    install: false,
  )
endif

# Recipe-level accuracy bench: evaluates the promoted retrieval recipes
# (convex WSDM z-fusion, fused-feedback RM3, fragment geometry) end-to-end
# against a reference fixture. Needs an out-of-tree fixture dir; no CI test.
recipe_accuracy_exe = executable('simeon_recipe_accuracy_bench',
  'recipe_accuracy_bench.cpp',
  dependencies: simeon_dep,
  install: false,
)

# Reusable, manifest-driven exact retrieval instrument. The support layer is
# shared with a unit-test target; fixtures and result artifacts stay out of CI.
embedding_experiment_exe = executable('simeon_embedding_experiment',
  ['embedding_experiment_bench.cpp', 'experiment_support.cpp',
   'fusion_experiment_support.cpp', 'coordinate_experiment_support.cpp',
   'family_atlas_experiment_support.cpp', 'phase3_experiment_support.cpp'],
  dependencies: simeon_dep,
  install: false,
)

hybrid_pq_bench_exe = executable('simeon_hybrid_pq_bench',
  ['hybrid_pq_bench.cpp', 'experiment_support.cpp'],
  dependencies: simeon_dep,
  install: false,
)

precision_rerank_bench_exe = executable('simeon_precision_rerank_bench',
  ['precision_rerank_bench.cpp', 'experiment_support.cpp'],
  dependencies: simeon_dep,
  install: false,
)

integrated_cascade_bench_exe = executable('simeon_integrated_cascade_bench',
  ['integrated_cascade_bench.cpp', 'experiment_support.cpp'],
  dependencies: simeon_dep,
  install: false,
)

# Reusable fragment-geometry workbench. It keeps corpus/fragment construction
# outside the online query loop, pairs latency distributions with qrel quality,
# and emits the same provenance-bearing JSONL contract as encoder experiments.
reranker_experiment_exe = executable('simeon_reranker_experiment',
  ['reranker_experiment_bench.cpp', 'reranker_experiment_support.cpp',
   'experiment_support.cpp'],
  dependencies: simeon_dep,
  install: false,
)

experiment_smoke_manifest = meson.project_source_root() / 'tests/data/experiment_smoke.exp'
experiment_smoke_fixture = meson.project_source_root() / 'tests/data/experiment_fixture'
test('simeon_embedding_experiment_smoke', embedding_experiment_exe,
  args: [experiment_smoke_manifest, '--fixture', experiment_smoke_fixture,
         '--split', 'dev', '--code-revision', 'ci'],
  suite: 'simeon',
  timeout: 30,
)

reranker_smoke_manifest = meson.project_source_root() / 'tests/data/reranker_experiment_smoke.exp'
test('simeon_reranker_experiment_smoke', reranker_experiment_exe,
  args: [reranker_smoke_manifest, '--fixture', experiment_smoke_fixture,
         '--split', 'dev', '--code-revision', 'ci'],
  suite: 'simeon',
  timeout: 30,
)

# RM1-build microbench: forward-index build_relevance_model vs the reference
# O(corpus) inverted scan, across corpus scales. Doubles as a bit-identity
# regression gate (exits non-zero on RM mismatch).
bench_prf_exe = executable('simeon_bench_prf',
  'bench_prf.cpp',
  dependencies: simeon_dep,
  install: false,
)

# Smoke-mode target that runs a very small sweep during meson test so CI
# can catch regressions without the full throughput run.
test('simeon_microbench_smoke', microbench_exe,
  args: ['200', '256'],
  suite: 'simeon',
  timeout: 120,
)

# Accuracy smoke — tiny corpus, one run per projection. Catches the "did
# we break topical structure?" regression without the full sweep.
test('simeon_accuracy_smoke', accuracy_exe,
  args: ['10', '40', '0.05'],
  suite: 'simeon',
  timeout: 120,
)

# AC smoke — 64 KiB input, small dictionaries only, catches regressions in
# build or match kernels without the full 1 MiB sweep.
test('simeon_aho_corasick_smoke', aho_corasick_exe,
  args: ['65536'],
  suite: 'simeon',
  timeout: 60,
)

# TextRank smoke — 20 docs × {4, 8, 16} sentences. Runs under a second.
test('simeon_text_rank_smoke', text_rank_exe,
  args: ['20'],
  suite: 'simeon',
  timeout: 30,
)

# PRF RM1-build smoke — two tiny scales; asserts forward/inverted RM bit-identity.
test('simeon_bench_prf_smoke', bench_prf_exe,
  args: ['500', '2000'],
  suite: 'simeon',
  timeout: 60,
)
