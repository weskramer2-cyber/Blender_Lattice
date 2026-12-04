# Blender Lattice

Blender Lattice turns a closed mesh solid into a beam lattice. The example is an original curved soft pad for a humanoid robot breastplate with a solid lower mounting band.

## Preview before generating

1. In Blender 4.5 or later, choose **Edit → Preferences → Get Extensions → Install from Disk** and select the add-on ZIP.
2. Select a closed mesh solid, or choose **Add Demo Breastplate** in the **Lattice** tab of the 3D View sidebar. Press **N** if the sidebar is hidden. For a generated lattice, **Show Source** reveals the original solid.
3. Choose your grid, unit cell, and target cell size. Open **Grid Placement** to set individual pitches, offsets, or rotation. Pitch overrides of zero use **Cell Size**. Cartesian and contour offsets shift the grid phase and extend coverage at the edges. Cylindrical offsets move the centerline and shift the axial phase.
4. Choose **Grid**, **Beams**, or **Voxels**, then select **Update Preview**. The estimate includes the fitted counts, effective generation voxel size, and a rough range of triangulated faces. Edits invalidate the overlay. Update it again to check the changes.
5. Choose **Generate Lattice** when the preview looks right. The new baked mesh is selected, the source goes out of view, and earlier results remain in the Outliner.

**Grid** shows the mapped cell guide. In Cartesian and cylindrical modes this guide can extend outside the stock. **Beams** shows centerlines clipped against the source, with the net drawn in gold. **Voxels** shows sampled beam occupancy over the centerlines. On dense parts the preview may use coarser voxels and display a subset of the occupied points. The panel reports the preview voxel separately from the generation voxel. Generation still trims the full beam volume against the source.

## Grids and unit cells

- **Follow Contours** bends a grid between two opposed faces. It works best with one continuous solid span through a pad along the chosen depth axis. Rotation and offsets move the grid within that plane.
- **Cartesian** uses a straight grid. Use it for general solids, including solids with multiple spans along one axis.
- **Cylindrical** wraps periodic cells around a local X, Y, or Z axis. Pitch controls set radial spacing, arc length at the outer rim, and axial spacing. The seam closes around the cylinder. The stock Boolean sets the final boundary.
- **Cubic**, **Body-Centered Cubic**, and **Octet** tile each of those grids. **Voronoi** uses the edges of a seeded three-dimensional cell network on Cartesian and contour grids. Change the seed to preview a different arrangement.

In **Beams and Surface Net**, choose a uniform diameter, a linear gradient along an object axis, or a source vertex group for thickness. Vertex weights are sampled from the nearest stock surface.

## Solid faces and surface net

The demo blank comes with **426 premarked faces** along its lower mounting band. The orange preview shows the regions selected for solid skin. **Solid Faces → Depth** is how far that skin extends inward, and zero disables it.

- To keep specific faces, select the source, enter Edit Mode, select faces, and choose **Keep Selected Faces** in the Lattice tab. **Select Solid Faces** reveals the current marked and painted regions. **Clear Selected Marks** clears the explicit marks on the selected faces.
- To paint a region, select the source and choose **Solid Faces → Paint Solid Faces**. It uses the selected vertex group or creates **Lattice Solid Faces**. A face qualifies when its mean vertex weight reaches the threshold and is above zero. Explicit marks and painted regions combine. Finish painting and update the preview to inspect the result.

The surface net runs across the two mapped faces of a **Follow Contours** grid with a periodic unit cell. It connects the exposed nodes at the cell boundaries and uses its own beam diameter. Cubic and BCC nets follow the cell borders. Octet also connects the face centers. The net and inner beams merge before trimming, so the final surface still follows the part envelope. Cartesian, cylindrical, and Voronoi options use their cell edges without a separate net.

## Mesh output

**Mesh Output** exposes the mesher, voxel size, sparse mesh adaptivity, detached-fragment cleanup, and smooth shading. Automatic resolution uses one-third of the smallest active diameter. A manual voxel above half that diameter also uses automatic resolution. **Auto** uses the dense beam field and switches to sparse OpenVDB when needed and supported by Blender. Choose **Sparse OpenVDB** to try a coarser surface tessellation using **Adaptivity**. Higher adaptivity reduces triangles and can soften small beam details.

The triangle estimate comes from beam surface area and voxel resolution. Junction overlap, clipping, preserved skin, and adaptivity affect the final count. Beam diameters are nominal. Printed dimensions, cushioning, and fit require physical validation.

## Develop locally

The add-on uses NumPy bundled with Blender. Run these from the repository root with Blender on PATH.

```powershell
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/smoke.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/fine_breastplate.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_preview.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_solid_faces.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_cylindrical_generation.py"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/tests/test_voronoi_integration.py"
New-Item -ItemType Directory -Force dist
blender --command extension build --source-dir "$PWD/blender_lattice" --output-dir "$PWD/dist"
blender -b --factory-startup --python-exit-code 1 --python "$PWD/scripts/create_demo.py"
```
