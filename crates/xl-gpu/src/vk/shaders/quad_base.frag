// The pixel stage of a quad mask variant whose pipeline has none
// (`vk::quad`): it writes nothing; the patch adds the mask's coverage.
// glslc --target-env=vulkan1.3 -O quad_base.frag -o quad_base.spv
#version 450
void main() {}
