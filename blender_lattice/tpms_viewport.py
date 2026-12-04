"""Render a depth-tested gyroid preview over the source stock."""

import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector


_MAX_VIEWPORT = 1600
_QUAD = ((-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0))
_UV = ((0, 0), (1, 0), (0, 1), (1, 1))
_LIGHT = Vector((0.32, 0.43, 0.84)).normalized()


def _surface_batch(vertices, faces):
    normals = np.zeros_like(vertices)
    a, b, c = (vertices[faces[:, index]] for index in range(3))
    face_normals = np.cross(b - a, c - a)
    for column in faces.T:
        np.add.at(normals, column, face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)

    interface = gpu.types.GPUStageInterfaceInfo("gyroid_preview")
    interface.smooth("VEC3", "surfaceNormal")
    shader_info = gpu.types.GPUShaderCreateInfo()
    shader_info.push_constant("MAT4", "viewProjection")
    shader_info.push_constant("VEC3", "lightDirection")
    shader_info.vertex_in(0, "VEC3", "position")
    shader_info.vertex_in(1, "VEC3", "normal")
    shader_info.vertex_out(interface)
    shader_info.fragment_out(0, "VEC4", "fragColor")
    shader_info.vertex_source("""
        void main()
        {
            surfaceNormal = normal;
            gl_Position = viewProjection * vec4(position, 1.0);
        }
    """)
    shader_info.fragment_source("""
        void main()
        {
            float light = abs(dot(normalize(surfaceNormal), lightDirection));
            float shade = 0.24 + 0.76 * light;
            fragColor = vec4(vec3(0.30, 0.93, 0.80) * shade, 0.94);
        }
    """)
    shader = gpu.shader.create_from_info(shader_info)
    batch = batch_for_shader(shader, "TRIS", {"position": vertices, "normal": normals}, indices=faces)
    return shader, batch


class ShadedPreview:
    def __init__(self, vertices, faces):
        self.shader, self.surface = _surface_batch(vertices, faces)
        self.image_shader = gpu.shader.from_builtin("IMAGE")
        self.quad = batch_for_shader(self.image_shader, "TRI_STRIP", {"pos": _QUAD, "texCoord": _UV})
        self.targets = {}

    def draw(self, context):
        # A private depth buffer lets the sheet occlude itself through the stock
        # outline, without altering object display settings or the viewport depth.
        viewport = gpu.state.viewport_get()
        width, height = viewport[2:]
        if width < 2 or height < 2:
            return
        scale = min(1.0, _MAX_VIEWPORT / max(width, height))
        size = (max(2, round(width * scale)), max(2, round(height * scale)))
        key = context.window.as_pointer(), context.region.as_pointer()
        target = self.targets.get(key)
        if target is None or (target.width, target.height) != size:
            if target is not None:
                target.free()
            target = self.targets[key] = gpu.types.GPUOffScreen(*size)

        blend = gpu.state.blend_get()
        depth = gpu.state.depth_test_get()
        mask = gpu.state.depth_mask_get()
        try:
            with target.bind():
                framebuffer = gpu.state.active_framebuffer_get()
                framebuffer.viewport_set(0, 0, *size)
                gpu.state.blend_set("NONE")
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.depth_mask_set(True)
                framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
                self.shader.bind()
                self.shader.uniform_float("viewProjection", context.region_data.perspective_matrix)
                self.shader.uniform_float("lightDirection", context.region_data.view_rotation @ _LIGHT)
                self.surface.draw(self.shader)

            gpu.state.viewport_set(*viewport)
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                gpu.matrix.load_identity()
                gpu.matrix.load_projection_matrix(Matrix.Identity(4))
                self.image_shader.bind()
                self.image_shader.uniform_sampler("image", target.texture_color)
                self.quad.draw(self.image_shader)
        finally:
            gpu.state.viewport_set(*viewport)
            gpu.state.depth_mask_set(mask)
            gpu.state.depth_test_set(depth)
            gpu.state.blend_set(blend)
