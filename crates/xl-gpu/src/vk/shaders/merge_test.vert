// Test of merged indirect draws (vk/merge.rs): each vertex counts itself
// in a histogram by (vertex, instance) and the triangle covers the target,
// its instance's number its colour.
// Compiled with: glslc --target-env=vulkan1.3 -O merge_test.vert -o merge_test_vert.spv
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Counts {
    uint c[];
};

layout(push_constant) uniform Push {
    uint64_t counts;
} p;

layout(location = 0) flat out uint instance;

void main() {
    atomicAdd(Counts(p.counts).c[(gl_VertexIndex & 255) + 256 * (gl_InstanceIndex & 255)], 1u);
    instance = uint(gl_InstanceIndex);
    uint v = uint(gl_VertexIndex) % 3u;
    gl_Position = vec4(v == 1u ? 3.0 : -1.0, v == 2u ? 3.0 : -1.0, 0.5, 1.0);
}
