// See merge_test.vert.
// Compiled with: glslc --target-env=vulkan1.3 -O merge_test.frag -o merge_test_frag.spv
#version 460
layout(location = 0) flat in uint instance;
layout(location = 0) out uint colour;
void main() {
    colour = instance;
}
