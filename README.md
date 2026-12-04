# Blender Lattice

Blender Lattice turns a closed mesh solid into a beam lattice. The first example is an original curved soft pad for a humanoid robot's breastplate, with a solid lower mounting band.

## Try the breastplate

1. In Blender 4.5 or later, open **Edit → Preferences → Get Extensions**, open the menu at the top right, then choose **Install from Disk** and select the add-on ZIP.
2. In the 3D View, press **N** and open the **Lattice** tab.
3. Choose **Add Demo Breastplate**, then **Generate Lattice**. Press **Numpad .** to frame the active object if needed.
4. Choose **Show Source** to select the solid again. In Edit Mode, use face selection and choose **Keep Selected Faces**, **Clear Selected Marks**, or **Select Marked Faces**.

The example .blend contains the source solid and baked lattice. The baked mesh is visible when the file opens, and a reference to the source lets the add-on switch back to it. Install the ZIP to generate or edit lattice settings. Both meshes can be inspected directly in Blender.

## Generate from your own solid

- Select a watertight mesh object and choose **Cubic**, **Body-Centered Cubic**, or **Octet**. **Cell Size** is the target pitch in millimeters. The grid uses evenly spaced cells across each fitted axis.
- Use **Follow Contours** for pads with one continuous solid interval along the chosen local depth axis. Pick **Cartesian** for solids with internal gaps or overhangs along that axis. In contour mode, **Surface Net** connects the lattice nodes on the two mapped faces.
- Use **Uniform** for one beam diameter, **Linear Gradient** for a start and end diameter along a local axis, or **Vertex Weights** to interpolate between those diameters with a source vertex group. Weight values come from the nearest stock surface. The surface net has its own diameter.
- Mark faces in Edit Mode and set **Solid Face Depth** to keep a skin under the marked area. A depth of zero skips the skin.
- **Voxel Size** defaults to automatic resolution at one-third of the smallest active beam diameter. A manual value above half that diameter also uses automatic resolution. Expand **Mesh Resolution** to enter a finer value or check the voxel size used for the last result.

The add-on evaluates the source mesh, maps a shared-node line graph, rasterizes tapered beams into a signed-distance volume, and extracts their union as a mesh. When a fine lattice outgrows the dense mesher, supported Blender builds use sparse OpenVDB meshing at the same voxel size. Blender's Manifold Boolean solver adds the thickened marked faces and intersects the result with the original solid. Cleanup removes detached, sub-voxel Boolean fragments. Generation creates a new mesh and hides the source in the current viewport. Previous results can be unhidden in the Outliner.

## Prototype scope

Contour mapping follows two opposed faces along one local axis. Cell shapes can stretch or compress as the distance between the faces changes. The surface net spans those opposing faces, with its perimeter trimmed to the same solid. Beam diameters are nominal. Small features and final mesh size depend on voxel resolution and source mesh quality.

The breastplate is a geometry test. Compression response, material choice, fit on a robot, and printability need separate physical validation.

## Develop locally

The add-on uses NumPy bundled with Blender. Run these from the repository root with Blender on PATH.

```powershell
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/smoke.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/fine_breastplate.py"
New-Item -ItemType Directory -Force dist
blender --command extension build --source-dir "$PWD/blender_lattice" --output-dir "$PWD/dist"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/scripts/create_demo.py"
```
