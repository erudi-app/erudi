#!/usr/bin/env bash
# Report a CUDA compile through ccache to the job summary.
#
# Usage (from the repository root): bash scripts/ci/ccache_report.sh
#
# Run after the CUDA compile by cuda-compile-cache.yml (which writes the CUDA
# compile cache) and by the CUDA legs of .github/actions/release-build (which
# restore it), even when the compile failed. It writes:
#
# - the runner image (ImageOS, ImageVersion, set on GitHub's hosted runners);
# - the C++ and CUDA compilers CMake configured, path and version, read from
#   the build folder (backend/forks/llama-cpp/build-cuda/CMakeFiles/<cmake
#   version>/CMake{CXX,CUDA}Compiler.cmake). ccache checks the compiler by
#   content (CCACHE_COMPILERCHECK=content): an image update that brings a new
#   MSVC or host compiler between the writer's compile and a tag misses every
#   object under an unchanged key, and comparing the two summaries shows it
#   (BUILD.md, "The CUDA compile cache");
# - ccache's statistics (`--show-stats --verbose`: hits, misses, uncacheable
#   calls, the cache's size against CCACHE_MAXSIZE), from $CCACHE and
#   $CCACHE_DIR.
#
# A leg that never configured or never installed ccache says so; the step that
# failed before it is what fails the job.
set -uo pipefail

build="backend/forks/llama-cpp/build-cuda"
summary="${GITHUB_STEP_SUMMARY:-/dev/stdout}"

{
  echo "### CUDA compile cache"
  echo
  echo "- Runner image: ${ImageOS:-unknown} ${ImageVersion:-unknown}"
  for lang in CXX CUDA; do
    file=$(find "$build/CMakeFiles" -maxdepth 2 -name "CMake${lang}Compiler.cmake" 2>/dev/null | head -n 1)
    if [ -n "$file" ]; then
      compiler=$(sed -n "s/^set(CMAKE_${lang}_COMPILER \"\(.*\)\")\$/\1/p" "$file" | head -n 1)
      version=$(sed -n "s/^set(CMAKE_${lang}_COMPILER_VERSION \"\(.*\)\")\$/\1/p" "$file" | head -n 1)
      echo "- ${lang} compiler: \`${compiler:-unknown}\` ${version:-unknown}"
    else
      echo "- ${lang} compiler: not configured"
    fi
  done
  echo
  if [ -n "${CCACHE:-}" ] && [ -x "$CCACHE" ]; then
    echo '```'
    "$CCACHE" --show-stats --verbose
    echo '```'
  else
    echo "ccache is not installed: no statistics."
  fi
} >> "$summary"
