// Fullscreen Triangle Vertex Shader (3 vertices, zero vertex buffer, Vulkan NDC)
// SV_Position.xy in fragment shader is exact pixel center (x + 0.5, y + 0.5) with y=0 at top,
// matching py_facet/models/base.py::make_texel_center_uv_grid() with zero Y-flip.

struct VSOutput {
    float4 pos : SV_Position;
};

[shader("vertex")]
VSOutput vertMain(uint vertexID : SV_VertexID) {
    static const float2 kPos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    VSOutput o;
    o.pos = float4(kPos[vertexID], 0.0, 1.0);
    return o;
}
