# libFuzzer harnesses. Clang-only, instrumented project-wide in top-level meson.build
# via -fsanitize=fuzzer-no-link so libsimeon code guides libFuzzer coverage.

if not has_libfuzzer
  subdir_done()
endif

fuzz_args = ['-fsanitize=fuzzer']
fuzz_link_args = ['-fsanitize=fuzzer']

fuzz_targets = {
  'fuzz_tokenize': 'fuzz_tokenize.cpp',
  'fuzz_encode': 'fuzz_encode.cpp',
  'fuzz_bm25': 'fuzz_bm25.cpp',
  'fuzz_flat_hash_map': 'fuzz_flat_hash_map.cpp',
  'fuzz_parsers': 'fuzz_parsers.cpp',
  'fuzz_geom': 'fuzz_geom.cpp',
}

foreach name, src : fuzz_targets
  executable(name, src,
    dependencies: simeon_dep,
    cpp_args: fuzz_args,
    link_args: fuzz_link_args,
  )
endforeach
