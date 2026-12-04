# Blender Lattice

Blender Lattice turns a closed solid mesh into a beam lattice. The example is a curved soft pad for a humanoid robot breastplate with a solid lower mounting band.

## 1. Prepare the solid

Install the ZIP from **Edit → Preferences → Get Extensions → Install from Disk**. In the 3D View sidebar, open **Lattice → Prepare Solid**. Select your source mesh or add the demo breastplate. **Show Source** switches back from a generated lattice.

- **Prepare Mesh Copy** welds close import seams and consolidates compatible planar facets into patches on separate working stock. It preserves creases, material boundaries, and existing lattice marks when supported. **Preparation Settings** exposes weld distance and planar tolerances. Use a positive **Target Edge** to subdivide coarse edges into a finer triangulation. **Show Original** switches back to the input mesh. Authored data such as UVs and vertex weights can require the copy to retain its original topology.
- **Clean Selections** fills small holes and narrow recesses, and can align nearby edge marks into a continuous rim. Narrow face strips between existing marks and a beam-edge rim can be filled up to the cleanup width. Choose **Faces**, **Edges**, or **Both**, and set **Cleanup Size** in millimeters. Cleanup edits the marks in place. New manual edge picks and erasures are respected by cleanup and feature-edge detection.
- **Pick Face Patches** marks a clicked face and adjacent faces within **Face Angle**. **Normal Smoothing** reduces the influence of jagged triangle normals while retaining creases. The picker limits both local and cumulative normal change from the first face. Coplanar triangles are picked together, and the angle limits how far a selection spreads around a curve. The orange overlay shows the faces that receive inward skin at **Solid Depth**. The demo starts with 426 marked lower mounting-band faces.
- **Find Feature Edges** adds candidates for beam edges. **Edge Angle** measures the surface normal turn. **Fillet Reach** lets the detector measure that turn across several facets and choose ridge candidates on rounded edges. Set the reach to zero for sharp creases only. Use **Pick Edges** to refine the purple marks, and the adjacent trash button to clear marks and rerun detection. **Show Hidden Edge Marks** reveals marks on the back through the stock.
- Click to mark, **Shift-click** to erase, and **Esc** to finish. Mouse navigation remains available while picking. Preparation runs in Object Mode and stores the marks on the source mesh.
- **Include Marked Edges** controls whether those edge centerlines join the lattice. They have their own **Diameter**. The source solid trims them along with the other beams.
- Existing files can still use a painted face mask. The preparation UI shows its group only when one is already assigned. Erasing an explicit face mark leaves the existing painted membership in effect.

These tools use the shape and connectivity available in the import. Where a desired boundary crosses a coarse triangle, set **Target Edge** when preparing the copy, then **Ctrl-click** to mark a single face. **Ctrl-Shift-click** erases a single face.

For separately exported surfaces, import the closed stock and the aligned open surface mesh into Blender. Select the closed stock, then choose the other object under **Prepare Solid → Separate Surface Mesh**. A single surface mesh can contain multiple disconnected patches. The preview shows these sheets in amber. Generation thickens them inward by **Solid Depth**, unions them with the lattice, and trims the result to the original stock.

For a colored import, use **Prepare Solid → Imported Surface Color**. Select the assigned **Material** or choose **Paint Color**, a color attribute, and the RGB color to keep. Use **Add Imported Marks** to add matching faces to the orange marks. These marks use **Solid Depth** and can be edited with the face picker. Paint can be stored on faces, points, or corners of the imported mesh.

## 2. Choose the lattice and how it follows the solid

Select the **Lattice** step and choose a lattice. Cubic, Body-Centered Cubic and Octet use a regular grid. **Grid Placement** exposes their axis pitch, offset, and rotation. A zero pitch override takes its value from **Cell Size**. Voronoi and Gyroid use their own placement and leave the Grid control disabled.

**Straight Depth** (previously **Follow Contours**) starts with a grid in the plane perpendicular to **Pad Depth Axis**. For each sampled grid position, a straight ray along that axis finds the opposing surfaces. The through-thickness grid points sit at fractions of the distance between those two hits. The outer layers take the shapes of the front and back, while depth lines share the selected axis. On the breastplate the default axis is local Y, so the footprint is XZ and the straight segments are easiest to see from the side.

**Normal-Aligned Depth** (previously **Surface Normals**) follows the selected surface normals through the pad and shifts the opposite endpoint along the far face. On the breastplate this creates depth lines that fan inward in the XY view. Choose the front, back, or both faces to guide the direction. The normal deflection tapers near tight rims to keep the grid ordered inside the stock. Cyan lines highlight the depth direction in the Grid preview.

**Radial Depth** wraps the grid around an automatically fitted centerline. Choose the **Cylinder Axis** along the part's length. The grid follows the arc and fits each cyan depth line through the wall. For a wraparound thigh shell, start with local Z. Under **Grid Placement**, adjust the two **Center Offsets**, **Arc Phase**, or the **Wall**, **Arc**, and **Axial** pitches. The preview lists the fitted center coordinates. Turn on **Edit Cylinder Axis** under **Grid Placement** to see the centerline and drag either arrow to shift it across the shell.

**Cartesian** uses a straight grid and clips the volume to the stock. Use it when the part has separated spans that do not follow a single shell.

Under **Beams and Surface Net**, turn on **Surface Net** to add front and back connections. With **Straight Depth** and **Normal-Aligned Depth**, the net uses shared nodes on the two fitted outer layers. With **Radial Depth**, it follows the inner and outer shell layers. With **Cartesian**, it projects the beam pattern onto the outer surfaces along **Net Depth Axis**.

**Voronoi** uses the seed and **Site Spacing** to place irregular sites in the stock's bounding box, then trims the beam network to the solid. Its optional surface net connects nearby beam ends that reach the visible front and back surfaces along **Net Depth Axis**. It drapes those connections on the surface and leaves openings clear.

**Gyroid (TPMS)** uses a continuous implicit sheet. **Period** controls the distance over which the pattern repeats. **Wall Thickness** controls the approximate full sheet thickness. The shaded preview shows the sheet shape and openings in 3D. The bake applies the selected thickness. For thin walls, the generator samples the center surface and offsets it on both sides, with **Sampling Step** controlling mesh detail separately from wall thickness. A zero sampling step starts at the automatic resolution and can increase when the intermediate mesh reaches its budget. The bake reports the step it used. The preview estimates the final trimmed mesh. Generation clips the sheet to the solid and includes marked solid faces and edge beams when enabled.

Set the net thickness with **Net Diameter**. The **Beams** preview uses gold for the net, teal for the main beam centerlines, and purple for marked edge beams.

## 3. Preview and generate

**Grid** shows the mapped cell guide. **Beams** shows clipped centerlines and the marked edge beams. The overlay includes a triangle estimate, fitted cell counts, and effective voxel size. With **Auto Preview** enabled, changes refresh after a short pause. The Lattice panel shows a progress bar and the current stage during preview updates and mesh generation. The bar advances between stages, including operations that can take several seconds. Predicted heavy previews wait for **Update Preview** and show a notice in the panel.

**Mesh Output** exposes the mesher, voxel size, sparse adaptivity, fragment cleanup, and smooth shading. Automatic voxel size is one-third of the smallest active diameter. A manual value above half that diameter also uses automatic resolution. Beam dimensions are nominal, and the triangle estimate varies with trim, junction overlap, and adaptivity. Generate to make the final mesh. Printability and cushioning require physical testing.

## Local development

The add-on uses NumPy bundled with Blender. Run from the repository root.

```powershell
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/smoke.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/fine_breastplate.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_preview.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_solid_faces.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_solid_picker.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_feature_edges.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_feature_edge_integration.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_normal_flow.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_normal_fan.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_voronoi_integration.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_preparation_workflow.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_mesh_preparation.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_selection_cleanup.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_surface_regions.py"
New-Item -ItemType Directory -Force dist
blender --command extension build --source-dir "$PWD/blender_lattice" --output-dir "$PWD/dist"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/scripts/create_demo.py"
```
