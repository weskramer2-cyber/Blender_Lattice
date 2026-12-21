# Blender Lattice

Blender Lattice turns a closed solid mesh into a beam or surface lattice. The example is a curved soft pad for a humanoid robot breastplate with a solid lower mounting band.

## 1. Prepare the solid

Install the ZIP from **Edit → Preferences → Get Extensions → Install from Disk**. In the 3D View sidebar, open **Lattice → Prepare Solid**. Select your source mesh or add the demo breastplate. **Show Source** switches back from a generated lattice.

- Open **Mesh Preparation** if the import needs repair. **Prepare Mesh Copy** welds close import seams and consolidates compatible planar facets into patches on separate working stock. It preserves creases, material boundaries, and existing lattice marks when supported. **Preparation Settings** exposes weld distance and planar tolerances. Use a positive **Target Edge** to subdivide coarse edges into a finer triangulation. **Show Original** switches back to the input mesh. Authored data such as UVs and vertex weights can require the copy to retain its original topology.
- **Pick Face Patches** marks a clicked face and adjacent faces within **Face Angle**. **Normal Smoothing** reduces the influence of jagged triangle normals while retaining creases. The picker limits both local and cumulative normal change from the first face. Coplanar triangles are picked together, and the angle limits how far a selection spreads around a curve. The orange overlay shows the faces marked to receive an inward skin. The demo starts with 426 marked lower mounting-band faces.
- Click to mark, **Shift-click** to erase, and **Esc** to finish. Mouse navigation remains available while picking. Preparation runs in Object Mode and stores the marks on the source mesh.
- Existing files can still use a painted face mask. The preparation UI shows its group only when one is already assigned. Erasing an explicit face mark leaves the existing painted membership in effect.

These tools use the shape and connectivity available in the import. Where a desired boundary crosses a coarse triangle, set **Target Edge** when preparing the copy, then **Ctrl-click** to mark a single face. **Ctrl-Shift-click** erases a single face.

For separately exported surfaces, import the closed stock and the aligned open surface mesh into Blender. Select the closed stock, then choose the other object under **Prepare Solid → Separate Surface Mesh**. A single surface mesh can contain multiple disconnected patches. If both meshes use millimeter coordinates, set **Scene Unit Scale** to `0.001` with **Use Millimeter Coordinates** under **Preview and Generate**. This changes the scene's unit interpretation while keeping both meshes in place. The preview shows these sheets in amber. Generation thickens them inward by **Solid Depth**, unions them with the lattice, and trims the result to the original stock.

For a colored import, use **Prepare Solid → Imported Surface Color**. Select the assigned **Material** or choose **Paint Color**, a color attribute, and the RGB color to keep. Use **Add Imported Marks** to add matching faces to the orange marks. These marks use **Solid Depth** and can be edited with the face picker. Paint can be stored on faces, points, or corners of the imported mesh.

**Find Feature Edges** adds candidates for beam edges. **Edge Angle** measures the surface normal turn. **Fillet Reach** lets the detector measure that turn across several facets and choose ridge candidates on rounded edges. Set the reach to zero for sharp creases only. Use **Pick Edges** to refine the purple marks, and the trash button beside **Pick Edges** to clear marks and rerun detection. **Show Hidden Edge Marks** reveals marks on the back through the stock.

**Clean Selections** fills small holes and narrow recesses, and can align nearby edge marks into a continuous rim. Narrow face strips between existing marks and a beam-edge rim can be filled up to the cleanup width. Choose **Faces**, **Edges**, or **Both**, and set **Cleanup Size** in millimeters. Cleanup edits the marks in place. New manual edge picks and erasures are respected by cleanup and feature-edge detection.

When the selections are ready, click **Continue to Lattice**.

## 2. Configure the lattice

The **Lattice** menu includes all 28 presets from the Houdini Lattice Library 2.1 by gschmid, plus Cubic, Body-Centered Cubic, and Voronoi. The Blender presets use the add-on's native meshing and trimming. Curves use sampled centerlines, and geometric operations such as Diamond reinforcement are adapted to the Blender wall controls.

- **Beam** includes Fluorite, Curved Fluorite, Torpedo, Diamond (Beam), Curved Diamond, Square Cell, Bubble Beam, Weave, XYZ Cross, Kelvin, Sine Wave, Pyramid, Twisted Square, and Octet. Square Cell shares Cubic geometry, and Pyramid shares Body-Centered Cubic geometry. XYZ Cross exposes its node ratio. Twisted Square exposes the size, rotation, and vertical spacing of its inner frames.
- **Hex** includes X-Hex, Rotated Hex, Tet Hex, and Honeycomb. The first three use braced hexagonal beam layers. Honeycomb uses continuous walls along the local Z axis.
- **Surface** includes Gyroid (TPMS), Diamond (Surface), Reinforced DMND, Schwartz, I-WP, Neovius, Lidinoid, Fischer-KS, DM3, and Holey DM3. Schwartz exposes the X and Y cosine weights. Holey DM3 repeats its hole arrangement over two periods in X and Y.

The Lattice panel shows the stock dimensions in millimeters and flags stock larger than 1 m. For example, Blender’s default cube reads 2,000 mm per side at the default scene unit scale.

**Unit Cell → Show Unit Cell** opens an editable cell beside the part preview. In **Rotate** mode, drag a colored ring or use the axis buttons to turn the cell in 90° steps about the grid axes. In **Crop** mode, drag the arrows or enter Min and Max for each cell-local axis (0 to 1). Teal shows the retained pattern, gray shows the original pattern, and the amber box marks the crop. Beam crops trim centerlines before the beam volume is built. Choose **Fit** beside a crop axis to stretch just that retained interval across a full repeat. Crop mode keeps the edit handles in the original cell coordinates, and Rotate mode shows the fitted result. The crop repeats with the cell and can leave gaps between repeats. To fill the thickness of a radial shell, fit the cell axis mapped to Wall and set Wall to **Fixed Count** of 1. Voronoi shows a site-pattern sample.

**Grid Placement** sets the mode independently for each repeat direction. **Fit** uses the requested size to fit whole beam cells and uses **Period** for periodic sheets. **Fixed Pitch** keeps the specified spacing, so open boundaries can clip partial cells. **Fixed Count** fits the specified number of repeats across the grid span. A closed radial wrap requires a pitch that closes the arc. Use the suggested count if the entered pitch would leave a seam. Radial and spherical pitches are measured at the fitted reference radius and wall thickness. Offsets and rotation still place the overall grid on the part.

**Kelvin** uses the edges of a space-filling truncated octahedron. **Cell Size** sets the target repeat pitch. Switch the preview to **Beams** to see the cell shape.

**Straight Depth** (previously **Follow Contours**) starts with a grid in the plane perpendicular to **Pad Depth Axis**. For each sampled grid position, a straight ray along that axis finds the opposing surfaces. The through-thickness grid points sit at fractions of the distance between those two hits. The outer layers take the shapes of the front and back, while depth lines share the selected axis. On the breastplate the default axis is local Y, so the footprint is XZ and the straight segments are easiest to see from the side.

**Normal-Aligned Depth** (previously **Surface Normals**) follows the selected surface normals through the pad and shifts the opposite endpoint along the far face. On the breastplate this creates depth lines that fan inward in the XY view. Choose the front, back, or both faces to guide the direction. The normal deflection tapers near tight rims to keep the grid ordered inside the stock. Cyan lines highlight the depth direction in the Grid preview.

**Radial Depth** wraps the grid around an automatically fitted centerline. Choose the **Cylinder Axis** along the part's length. The grid follows the arc and fits each cyan depth line through the wall. For a wraparound thigh shell, start with local Z. Under **Grid Placement**, adjust the two **Center Offsets**, **Arc Phase**, or the **Wall**, **Arc**, and **Axial** pitches. The preview lists the fitted center coordinates. Turn on **Edit Cylinder Axis** under **Grid Placement** to see the centerline and drag either arrow to shift it across the shell.

**Spherical Depth** fits a center to a dome-shaped shell and projects a two-way grid from that point onto the inner and outer surfaces. The two grid directions meet at the crown without a longitude seam. Start with **Crown Direction** set to **Automatic**. Under **Grid Placement**, adjust **Wall**, **U**, and **V** pitch, **Crown Rotation**, or the **Center Offsets**. The preview lists the fitted sphere center. Use a watertight shell with an open side opposite its crown. Spacing is specified near the crown and changes as the grid wraps toward the rim.

**Cartesian** uses a straight grid and clips the volume to the stock. Use it when the part has separated spans that do not follow a single shell.

Under **Beams and Surface Net**, turn on **Surface Net** to add front and back connections. With **Straight Depth** and **Normal-Aligned Depth**, the net uses shared nodes on the two fitted outer layers. With **Radial Depth** and **Spherical Depth**, it follows the inner and outer shell layers. In these fitted grids, Kelvin's net joins the facing tips of neighboring diamonds on both surfaces. With **Cartesian**, the net projects the beam pattern onto the outer surfaces along **Net Depth Axis**.

**Voronoi** uses the seed and **Site Spacing** to place irregular sites in the stock's bounding box, then trims the beam network to the solid. Its optional surface net connects nearby beam ends that reach the visible front and back surfaces along **Net Depth Axis**. It drapes those connections on the surface and leaves openings clear.

The **Surface** presets use continuous implicit sheets. **Period** controls the base repeat distance. **Wall Thickness** controls the approximate full sheet thickness. Honeycomb uses the same controls for the channel pattern and wall thickness. The shaded preview shows the sheet shape and openings in 3D. The bake applies the selected thickness. For thin Surface sheets, the generator samples the center surface and offsets it on both sides, with **Sampling Step** controlling mesh detail separately from wall thickness. Honeycomb uses a volume sample and needs a step small enough to resolve the wall. A zero sampling step starts at the automatic resolution and can increase when the intermediate mesh reaches its budget. The bake reports the step it used. The preview estimates the final trimmed mesh. Generation clips the sheet to the solid and includes marked solid faces and edge beams when enabled.

Set the net thickness with **Net Diameter**. The **Beams** preview uses gold for the net, teal for the main beam centerlines, and purple for marked edge beams.

Open **Solid Faces and Edge Beams** to set the inward **Solid Depth** for marked faces and the separate surface mesh. **Include Marked Edges** adds their centerlines to the lattice at **Edge Diameter**. The source solid trims them along with the other beams.

**Mesh Output** exposes the mesher, voxel size, sparse adaptivity, fragment cleanup, and smooth shading. Automatic voxel size is one-third of the smallest active diameter. A manual value above half that diameter also uses automatic resolution.

## 3. Preview and generate

In **Preview and Generate**, **Grid** shows the mapped cell guide. **Beams** shows clipped centerlines and the marked edge beams. The overlay includes a triangle estimate, fitted cell counts, and effective voxel size. With **Auto Preview** enabled, changes refresh after a short pause. The Lattice panel shows a progress bar and the current stage during preview updates and mesh generation. The bar advances between stages, including operations that can take several seconds. Predicted heavy previews wait for **Update Preview** and show a notice in the panel.

Beam dimensions are nominal, and the triangle estimate varies with trim, junction overlap, and adaptivity. Click **Generate Lattice** to make the final mesh. Printability and cushioning require physical testing.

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
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_cell_library.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_preparation_workflow.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_mesh_preparation.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_selection_cleanup.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_surface_regions.py"
New-Item -ItemType Directory -Force dist
blender --command extension build --source-dir "$PWD/blender_lattice" --output-dir "$PWD/dist"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/scripts/create_demo.py"
```

## Feedback

Open **Lattice → Feedback** and choose **Report a Bug** or **Request a Feature**. The add-on opens a prefilled GitHub form in your browser for review and submission. You can also open [GitHub Issues](https://github.com/weskramer2-cyber/Blender_Lattice/issues) directly.
