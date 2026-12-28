#!/bin/sh
# Regenerates triangle_vert.h / triangle_frag.h. Needs glslangValidator.
set -e
cd "$(dirname "$0")"
for stage in vert frag; do
    glslangValidator -V --target-env vulkan1.0 --vn "kTriangle_$stage" -o "triangle_$stage.h" "triangle.$stage"
done
