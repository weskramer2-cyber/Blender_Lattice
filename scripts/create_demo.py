"""Create the breastplate example from the add-on in factory-startup Blender."""

import argparse
from pathlib import Path
import sys

import bpy
from mathutils import Vector


STEM = "breastplate_lattice"
VIEW_TARGET = Vector((0, 0.025, 0.005))
CAMERA_POSITION = (0.37, -0.80, 0.24)
LATTICE_COLOR = (0.095, 0.27, 0.25, 1.0)


def arguments():
    repo = Path(__file__).resolve().parent.parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-dir", type=Path, default=repo,
                     help="Directory containing the blender_lattice package")
    cli.add_argument("--output-dir", type=Path, default=repo / "examples")
    cli.add_argument("--no-render", action="store_true")
    return cli.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def material(name, color, roughness):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    shader = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = roughness
    return mat


def aim_at(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def link_rig_object(rig, name, data, location):
    obj = bpy.data.objects.new(name, data)
    rig.objects.link(obj)
    obj.location = location
    obj.hide_set(True)
    return obj


def area_light(rig, name, location, power, size, color):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.shape = "DISK"
    light.size = size
    light.color = color
    aim_at(link_rig_object(rig, name, light, location), VIEW_TARGET)


def add_preview_rig(scene):
    rig = bpy.data.collections.new("Preview rig")
    scene.collection.children.link(rig)
    camera_data = bpy.data.cameras.new("Breastplate preview")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 0.52
    camera = link_rig_object(rig, camera_data.name, camera_data, CAMERA_POSITION)
    aim_at(camera, VIEW_TARGET)
    scene.camera = camera

    backdrop = bpy.data.meshes.new("Preview backdrop")
    edge = 20
    backdrop.from_pydata(
        [(-edge, -edge, 0), (edge, -edge, 0), (edge, edge, 0), (-edge, edge, 0)],
        [],
        [(0, 1, 2, 3)],
    )
    backdrop.materials.append(material("Slate backdrop", (0.024, 0.031, 0.040, 1.0), 0.84))
    link_rig_object(rig, "Preview backdrop", backdrop, (0, 0, -0.158))

    area_light(rig, "Key", (-0.30, -0.49, 0.46), 52, 0.44, (0.88, 0.96, 1.0))
    area_light(rig, "Fill", (0.42, -0.30, 0.08), 15, 0.34, (0.79, 0.90, 1.0))
    area_light(rig, "Rim", (0.21, 0.24, 0.35), 46, 0.25, (1.0, 0.86, 0.68))
    return camera


def configure_viewports(camera):
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.show_region_ui = True
            space.overlay.show_cursor = False
            space.overlay.show_floor = False
            space.overlay.show_axis_x = False
            space.overlay.show_axis_y = False
            space.shading.type = "SOLID"
            space.shading.color_type = "OBJECT"
            space.shading.background_type = "VIEWPORT"
            space.shading.background_color = (0.026, 0.034, 0.045)
            region = space.region_3d
            region.view_perspective = "ORTHO"
            region.view_rotation = camera.rotation_euler.to_quaternion()
            region.view_location = VIEW_TARGET
            region.view_distance = 0.53


def configure_render(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.view_settings.view_transform = "AgX"
    scene.world.use_nodes = True
    background = next(node for node in scene.world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (0.34, 0.42, 0.57, 1.0)
    background.inputs["Strength"].default_value = 0.27
    scene.render.resolution_x = 1320
    scene.render.resolution_y = 1020
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = f"//{STEM}.png"


def main():
    if not bpy.app.background:
        raise RuntimeError("Run this script in background Blender with factory startup.")
    args = arguments()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source_dir.resolve()))
    import blender_lattice

    blender_lattice.register()
    scene = bpy.context.scene
    for obj in tuple(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.collection.name = "Breastplate"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"

    if "FINISHED" not in bpy.ops.lattice.add_breastplate():
        raise RuntimeError("Could not create the breastplate source.")
    source = bpy.context.active_object
    if "FINISHED" not in bpy.ops.lattice.generate():
        raise RuntimeError("Could not generate the breastplate lattice.")
    lattice = bpy.context.active_object
    if lattice == source:
        raise RuntimeError("The add-on did not select its generated lattice.")
    lattice.name = "Humanoid Breastplate - BCC Lattice"
    lattice.color = LATTICE_COLOR
    lattice.data.materials.clear()
    lattice.data.materials.append(material("Muted teal padding", LATTICE_COLOR, 0.42))
    source.hide_render = True

    camera = add_preview_rig(scene)
    configure_viewports(camera)
    configure_render(scene)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output / f"{STEM}.blend"), compress=True)
    if not args.no_render:
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
