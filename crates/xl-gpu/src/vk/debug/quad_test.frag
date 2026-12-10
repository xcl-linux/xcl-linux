// A pixel stage shaped as dxil-spirv's: a push constant block of words and
// early fragment tests (`vk::quad`'s GPU test).
// glslc --target-env=vulkan1.3 -O quad_test.frag -o quad_test.spv
#version 450
layout(early_fragment_tests) in;
layout(push_constant) uniform RootConstants { uint color; uint unused; } registers;
layout(location = 0) out vec4 target;
void main() { target = unpackUnorm4x8(registers.color); }
