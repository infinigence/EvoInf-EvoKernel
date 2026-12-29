#!/usr/bin/env bash
# Source this file to configure EvoInf-EvoKernel (hiker) for Iluvatar CoreX GPUs
# (BI-V150 / ivcore11 and TG-V300 / ivcore30).
#
# Usage:
#   source scripts/env_iluvatar.sh

export COREX_HOME="${COREX_HOME:-/usr/local/corex}"
if [[ -d "${COREX_HOME}/bin" && ":${PATH}:" != *":${COREX_HOME}/bin:"* ]]; then
  export PATH="${COREX_HOME}/bin:${PATH}"
fi

_add_ld_path() {
  local dir="$1"
  if [[ -d "${dir}" && ":${LD_LIBRARY_PATH:-}:" != *":${dir}:"* ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${dir}"
  fi
}

_add_ld_path "${COREX_HOME}/lib64"
_add_ld_path "${COREX_HOME}/lib"
_add_ld_path "/usr/local/openmpi/lib"

# On hosts where libimex_client.so is installed outside ${COREX_HOME}/lib64,
# set COREX_EXTRA_LIBDIR to its directory before sourcing this script.
if [[ -n "${COREX_EXTRA_LIBDIR:-}" ]]; then
  _add_ld_path "${COREX_EXTRA_LIBDIR}"
fi

unset -f _add_ld_path

export HIKER_ACCEL="${HIKER_ACCEL:-iluvatar}"
export HIKER_EXEC="${HIKER_EXEC:-direct}"
export HIKER_NO_CONTAINER="${HIKER_NO_CONTAINER:-1}"
