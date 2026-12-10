#version 450
layout(location = 0) out vec4 c0;
layout(location = 1) out vec4 c1;
layout(location = 2) out vec4 c2;
layout(location = 3) out vec4 c3;
void main() { c0 = vec4(1, 0, 1, 1); c1 = c0; c2 = c0; c3 = c0; }
