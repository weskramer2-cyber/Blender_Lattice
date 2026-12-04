"""Advance lattice work on Blender's main thread between UI redraws."""

from dataclasses import dataclass
from time import monotonic

import bpy
from bpy.app.handlers import persistent


_PHASE_DELAY = 0.08
_ACTIVE = None


@dataclass
class Job:
    window: object
    area: object
    scene: object
    view_layer: object
    manager: object
    title: str
    iterator: object
    on_finish: object
    on_error: object
    scheduled: bool
    event_timer: object = None
    status: str = "RUNNING"
    phase: str = "Starting"
    fraction: float = 0.0
    due: float = 0.0
    error: str | None = None


def active():
    return _ACTIVE


def _redraw(manager):
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _window_exists(job):
    return any(window == job.window for window in job.manager.windows)


def _valid(job):
    return (
        _window_exists(job)
        and job.window.scene == job.scene
        and job.window.view_layer == job.view_layer
        and any(area == job.area for area in job.window.screen.areas)
    )


def _override(job):
    region = next((item for item in job.area.regions if item.type == "WINDOW"), None)
    return bpy.context.temp_override(window=job.window, area=job.area, region=region)


def start(window, area, scene, title, iterator, on_finish=None, on_error=None, *, schedule=True):
    """Start one job and give Blender a frame to display it before planning."""
    global _ACTIVE
    if _ACTIVE is not None:
        iterator.close()
        return None
    manager = bpy.context.window_manager
    job = Job(window, area, scene, window.view_layer, manager, title, iterator,
              on_finish, on_error, schedule, due=monotonic() + _PHASE_DELAY)
    if not schedule:
        job.event_timer = manager.event_timer_add(_PHASE_DELAY, window=window)
    _ACTIVE = job
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=_PHASE_DELAY)
    _redraw(manager)
    return job


def _end(job, status):
    global _ACTIVE
    job.status = status
    _ACTIVE = None
    if job.event_timer is not None:
        try:
            job.manager.event_timer_remove(job.event_timer)
        except (ReferenceError, RuntimeError):
            # Closing the originating window can remove its timer first.
            pass
        job.event_timer = None
    _redraw(job.manager)


def advance(job):
    if job is not _ACTIVE or monotonic() < job.due:
        return
    if not _valid(job):
        cancel(job)
        return

    with _override(job):
        try:
            job.fraction, job.phase = next(job.iterator)
        except StopIteration as stop:
            _end(job, "FINISHED")
            if job.on_finish is not None:
                job.on_finish(stop.value)
        except Exception as error:
            job.error = str(error)
            _end(job, "ERROR")
            if not isinstance(error, (ValueError, RuntimeError)):
                print(f"Lattice job error ({type(error).__name__}): {error}")
            if job.on_error is not None:
                job.on_error(error)
        else:
            job.due = monotonic() + _PHASE_DELAY
            _redraw(job.manager)


def cancel(job=None, *, notify=True):
    job = _ACTIVE if job is None else job
    if job is None or job is not _ACTIVE:
        return
    try:
        if _valid(job):
            with _override(job):
                job.iterator.close()
                if notify and job.on_finish is not None:
                    job.on_finish(None)
        else:
            job.iterator.close()
            if notify and job.on_finish is not None:
                job.on_finish(None)
    finally:
        _end(job, "CANCELLED")


def _tick():
    job = _ACTIVE
    if job is not None:
        if job.scheduled:
            advance(job)
        elif not _valid(job):
            cancel(job)
    return _PHASE_DELAY if _ACTIVE is not None else None


@persistent
def _cancel_before_scene_change(_):
    cancel(notify=False)


def register():
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(_cancel_before_scene_change)


def unregister():
    cancel(notify=False)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(_cancel_before_scene_change)
