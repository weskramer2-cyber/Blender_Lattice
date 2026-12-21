"""Open GitHub issue forms with a small, editable set of version details."""

from pathlib import Path
import tomllib
from urllib.parse import urlencode

import bpy


ISSUES_URL = "https://github.com/weskramer2-cyber/Blender_Lattice/issues"


def issue_form_url(report, settings):
    with Path(__file__).with_name("blender_manifest.toml").open("rb") as file:
        version = tomllib.load(file)["version"]
    fields = {
        "template": {"BUG": "bug_report.yml", "FEATURE": "feature_request.yml"}[report],
        "blender_version": bpy.app.version_string,
        "extension_version": version,
    }
    if report == "BUG" and settings is not None:
        fields["lattice_settings"] = f"Lattice: {settings.cell}; grid: {settings.mapping}"
    return f"{ISSUES_URL}/new?{urlencode(fields)}"


class LATTICE_OT_open_feedback(bpy.types.Operator):
    bl_idname = "lattice.open_feedback"
    bl_label = "Open GitHub Feedback Form"
    bl_description = "Open a prefilled GitHub form in your browser for review and submission"

    report_type: bpy.props.EnumProperty(items=(
        ("BUG", "Report a Bug", "Describe what happened and how to reproduce it"),
        ("FEATURE", "Request a Feature", "Describe what you want to do in Blender Lattice"),
    ))

    def execute(self, context):
        settings = getattr(context.scene, "lattice_settings", None)
        return bpy.ops.wm.url_open(url=issue_form_url(self.report_type, settings))


class LATTICE_PT_feedback(bpy.types.Panel):
    bl_label = "Feedback"
    bl_parent_id = "LATTICE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator("lattice.open_feedback", text="Report a Bug").report_type = "BUG"
        col.operator("lattice.open_feedback", text="Request a Feature").report_type = "FEATURE"
