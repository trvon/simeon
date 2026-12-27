project('simeon', 'cpp',
  version: '0.1.0',
  license: 'GPL-3.0-or-later',
  default_options: [
    'cpp_std=c++20',
    'warning_level=3',
    'werror=false',
    'buildtype=debugoptimized',
    'b_ndebug=if-release',
    'b_pie=true',
  ],
  meson_version: '>=0.63.0',
)

cpp = meson.get_compiler('cpp')
host_cpu = host_machine.cpu_family()

extra_cpp_args = []
extra_link_args = []

# --- Hardening flags (adapted from yams root meson.build) ---
if get_option('enable_hardening')
  if cpp.get_id() == 'msvc' or cpp.get_id() == 'clang-cl'
    extra_cpp_args += ['/GS', '/sdl']
    if cpp.has_argument('/guard:cf')
      extra_cpp_args += '/guard:cf'
      extra_link_args += '/guard:cf'
    endif
  else
    extra_cpp_args += '-D_GLIBCXX_ASSERTIONS'
    _libcxx_mode = get_option('libcxx_hardening')
    if _libcxx_mode != 'none' and cpp.get_id() == 'clang'
      extra_cpp_args += '-D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_' + _libcxx_mode.to_upper()
    endif
    extra_cpp_args += cpp.get_supported_arguments(
      '-fstack-protector-strong',
      '-fstack-clash-protection',
    )
    if host_machine.system() == 'linux'
      if host_cpu == 'x86_64'
        extra_cpp_args += cpp.get_supported_arguments('-fcf-protection=full')
      elif host_cpu == 'aarch64'
        extra_cpp_args += cpp.get_supported_arguments('-mbranch-protection=standard')
      endif
      foreach _lf : ['-Wl,-z,relro', '-Wl,-z,now', '-Wl,-z,noexecstack']
        if cpp.has_link_argument(_lf)
          extra_link_args += _lf
        endif
      endforeach
    endif
    if get_option('optimization') not in ['0', 'g']
      extra_cpp_args += ['-U_FORTIFY_SOURCE', '-D_FORTIFY_SOURCE=3']
      extra_cpp_args += cpp.get_supported_arguments('-ftrivial-auto-var-init=zero')
    endif
  endif
endif

# --- Compile-time safety checks (Clang) ---
if cpp.get_id() == 'clang'
  extra_cpp_args += cpp.get_supported_arguments(
    '-Werror=dangling',
    '-Werror=return-stack-address',
    '-Wthread-safety',
    '-Werror=thread-safety',
  )
  extra_cpp_args += '-D_LIBCPP_ENABLE_THREAD_SAFETY_ANNOTATIONS'
endif

# --- Sanitizer ergonomics ---
_san = '@0@'.format(get_option('b_sanitize'))
if _san not in ['none', '[]', '']
  extra_cpp_args += cpp.get_supported_arguments('-fno-omit-frame-pointer')
  if _san.contains('undefined')
    extra_cpp_args += cpp.get_supported_arguments('-fno-sanitize-recover=undefined')
  endif
endif

# --- libFuzzer coverage instrumentation for libsimeon ---
has_libfuzzer = false
if get_option('enable_fuzz')
  if cpp.get_id() != 'clang'
    warning('simeon: enable_fuzz=true ignored; libFuzzer requires clang')
  else
    _libfuzzer_probe = '''
    #include <cstddef>
    #include <cstdint>
    extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t*, std::size_t) { return 0; }
    '''
    if cpp.has_argument('-fsanitize=fuzzer-no-link') and cpp.links(_libfuzzer_probe, args: ['-fsanitize=fuzzer'], name: 'libFuzzer runtime')
      has_libfuzzer = true
      extra_cpp_args += ['-fsanitize=fuzzer-no-link', '-fno-omit-frame-pointer']
      if _san in ['none', '[]', '']
        extra_cpp_args += ['-fsanitize=address,undefined', '-fno-sanitize-recover=undefined']
        extra_link_args += ['-fsanitize=address,undefined']
      endif
      message('simeon: libFuzzer coverage instrumentation enabled project-wide')
    else
      warning('simeon: enable_fuzz=true ignored; libFuzzer runtime unavailable for this clang')
    endif
  endif
endif

if get_option('enable_coverage')
  if cpp.get_id() == 'clang'
    extra_cpp_args += ['-fprofile-instr-generate', '-fcoverage-mapping']
    extra_link_args += ['-fprofile-instr-generate', '-fcoverage-mapping']
    message('simeon: clang source-based coverage enabled')
  elif cpp.get_id() == 'gcc'
    extra_cpp_args += ['--coverage'] + cpp.get_supported_arguments('-fprofile-update=atomic')
    extra_link_args += ['--coverage']
    message('simeon: gcov coverage enabled')
  else
    warning('simeon: enable_coverage=true ignored; unsupported compiler @0@'.format(cpp.get_id()))
  endif
endif

simd_defines = []
simd_flags_neon = []
simd_flags_avx2 = []

has_neon = false
has_avx2 = false

if host_cpu == 'aarch64' and get_option('enable_simd_neon')
  neon_probe = '''
  #include <arm_neon.h>
  int main() {
      float32x4_t v = vdupq_n_f32(1.0f);
      (void)v;
      return 0;
  }
  '''
  if cpp.compiles(neon_probe, name: 'aarch64 NEON')
    has_neon = true
    simd_defines += '-DSIMEON_HAS_NEON=1'
    message('simeon: NEON enabled (aarch64 baseline)')
  endif
elif host_cpu in ['x86', 'x86_64'] and get_option('enable_simd_avx2')
  avx2_probe = '''
  #include <immintrin.h>
  #if !defined(__AVX2__)
  #error avx2 macro not set
  #endif
  int main() {
      __m256 v = _mm256_set1_ps(1.0f);
      __m256 r = _mm256_fmadd_ps(v, v, v);
      (void)r;
      return 0;
  }
  '''
  # MSVC ignores unknown -m flags with a warning (the probe would false-pass
  # while avx2.cpp's __AVX2__ guard stays off -> link errors); it needs
  # /arch:AVX2, which defines __AVX2__ and implies FMA.
  if cpp.get_argument_syntax() == 'msvc'
    avx2_args = ['/arch:AVX2']
  else
    avx2_args = ['-mavx2', '-mfma']
  endif
  if cpp.compiles(avx2_probe, args: avx2_args, name: 'AVX2+FMA')
    has_avx2 = true
    simd_flags_avx2 += avx2_args
    simd_defines += '-DSIMEON_HAS_AVX2=1'
    message('simeon: AVX2+FMA enabled')
  endif
endif

simeon_inc = include_directories('include')

common_srcs = [
  'src/tokenizer.cpp',
  'src/hasher.cpp',
  'src/hash_xxh64.cpp',
  'src/hash_crc32c.cpp',
  'src/hash_tabulation.cpp',
  'src/projection.cpp',
  'src/pq.cpp',
  'src/simeon.cpp',
  'src/bm25.cpp',
  'src/fusion.cpp',
  'src/minhash.cpp',
  'src/tokenizer_bpe.cpp',
  'src/matryoshka.cpp',
  'src/pmi.cpp',
  'src/hashed_idf.cpp',
  'src/query_router.cpp',
  'src/prf.cpp',
  'src/concept_mining.cpp',
  'src/corpus_adapter.cpp',
  'src/retrieval_strategy.cpp',
  'src/aho_corasick.cpp',
  'src/text_rank.cpp',
  'src/fragment_geometry.cpp',
  'src/static_embedding.cpp',
  'src/geom_calibration.cpp',
  'src/geom_rotation.cpp',
  'src/geom_sq8.cpp',
  'src/arch/scalar.cpp',
  'src/persistent_homology.cpp',
]

arch_srcs = []
if has_neon
  arch_srcs += 'src/arch/neon.cpp'
endif

simeon_avx2_link_whole = []
if has_avx2
  simeon_avx2_obj = static_library('simeon_avx2',
    'src/arch/avx2.cpp',
    include_directories: simeon_inc,
    cpp_args: simd_defines + simd_flags_avx2 + extra_cpp_args,
    install: false,
  )
  simeon_avx2_link_whole += simeon_avx2_obj
endif

simeon_lib = static_library('simeon',
  common_srcs + arch_srcs,
  include_directories: simeon_inc,
  cpp_args: simd_defines + extra_cpp_args,
  link_args: extra_link_args,
  link_whole: simeon_avx2_link_whole,
  install: true,
)

simeon_dep = declare_dependency(
  link_with: simeon_lib,
  include_directories: simeon_inc,
  compile_args: simd_defines + extra_cpp_args,
  link_args: extra_link_args,
)

meson.override_dependency('simeon', simeon_dep)

pkg = import('pkgconfig')
pkg.generate(simeon_lib,
  name: 'simeon',
  description: 'Simeon: training-free embedding backend',
  subdirs: ['simeon'],
)

install_headers(
  [
    'include/simeon/simeon.hpp',
    'include/simeon/tokenizer.hpp',
    'include/simeon/hasher.hpp',
    'include/simeon/projection.hpp',
    'include/simeon/pq.hpp',
    'include/simeon/simd.hpp',
    'include/simeon/bm25.hpp',
    'include/simeon/flat_hash_map_u64.hpp',
    'include/simeon/retrieval.hpp',
    'include/simeon/fusion.hpp',
    'include/simeon/minhash.hpp',
    'include/simeon/tokenizer_bpe.hpp',
    'include/simeon/hash_tabulation.hpp',
    'include/simeon/matryoshka.hpp',
    'include/simeon/pmi.hpp',
    'include/simeon/hashed_idf.hpp',
    'include/simeon/manifold.hpp',
    'include/simeon/query_router.hpp',
    'include/simeon/prf.hpp',
    'include/simeon/concept_mining.hpp',
    'include/simeon/corpus_adapter.hpp',
    'include/simeon/retrieval_strategy.hpp',
    'include/simeon/aho_corasick.hpp',
    'include/simeon/text_rank.hpp',
    'include/simeon/fragment_geometry.hpp',
    'include/simeon/persistent_homology.hpp',
    'include/simeon/static_embedding.hpp',
  ],
  subdir: 'simeon',
)

install_headers(
  [
    'include/simeon/detail/ascii.hpp',
  ],
  subdir: 'simeon/detail',
)

install_headers(
  [
    'include/simeon/geom/manifold.hpp',
    'include/simeon/geom/calibration.hpp',
    'include/simeon/geom/rotation.hpp',
    'include/simeon/geom/sq8.hpp',
  ],
  subdir: 'simeon/geom',
)

install_headers(
  [
    'include/simeon/embed/concepts.hpp',
    'include/simeon/embed/token_table.hpp',
    'include/simeon/embed/hybrid.hpp',
    'include/simeon/embed/hashed_encoder.hpp',
  ],
  subdir: 'simeon/embed',
)

if get_option('enable_tests')
  subdir('tests')
endif

if get_option('enable_benchmarks')
  subdir('benchmarks')
endif

if get_option('enable_fuzz')
  subdir('tests/fuzz')
endif

summary({
  'C++ Standard': get_option('cpp_std'),
  'Build Type': get_option('buildtype'),
  'NEON': has_neon,
  'AVX2+FMA': has_avx2,
  'Tests': get_option('enable_tests'),
  'Benchmarks': get_option('enable_benchmarks'),
  'Fuzz harnesses': get_option('enable_fuzz'),
  'Coverage': get_option('enable_coverage'),
}, section: 'simeon configuration')
