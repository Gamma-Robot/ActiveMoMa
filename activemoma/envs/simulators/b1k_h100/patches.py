"""Runtime patches that let OmniGibson 3.7 run on a physics-only Isaac Sim 4.5 app.

Nothing in the OmniGibson checkout is edited. Each patch replaces one render-dependent path:

- ``_launch_app``: start Kit from ``physics_only.kit`` with no viewport, hotkeys or livestream.
- Contact sensor: ``isaacsim.sensors.physics`` pulls in Replicator, so a stand-in built on PhysX contact
  reports serves ``og.sim.contact_sensor``. It keeps each contact pair until PhysX reports it lost, as the Isaac
  sensor does: a body at rest falls asleep and is then absent from the per-step reports.
- ``omni.replicator.core``: a stub with the one helper OmniGibson imports at module level.
- ``MaterialPrim``: skip the MDL shader registry (``omni.kit.usd.mdl``); unauthored inputs read as None (state
  re-tints are skipped for materials without a tint).
- ``VisionSensor``: no render products or annotators; frames come from ``StageRenderer`` (nvdiffrast).
- ``omni.kit.commands``: lighting-menu commands that only exist in the viewport extensions are no-ops.
- ``CuRoboMotionGenerator.update_obstacles``: collision meshes are placed by their link's PhysX pose, as the
  renderer places movable links (USD poses go stale once PhysX stops writing them back).
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import types
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

KIT_FILE = Path(__file__).with_name("physics_only.kit")
RENDER_ONLY_COMMANDS = {"SetLightingMenuModeCommand"}
# Same list as other Isaac Sim workers on these H100 machines enforce.
FORBIDDEN_EXTENSION_PREFIXES = (
    "isaacsim.sensors.camera", "isaacsim.sensors.rtx", "isaacsim.replicator", "omni.hydra.rtx",
    "omni.kit.capture", "omni.kit.livestream", "omni.kit.renderer", "omni.kit.usd.mdl", "omni.kit.viewport",
    "omni.kit.widget.viewport", "omni.kit.window.movie_capture", "omni.kit.xr", "omni.replicator", "omni.rtx",
    "omni.services.livestream", "omni.services.stream", "omni.syntheticdata", "rtx.",
)


# ---------------------------------------------------------------------- app launch


def _launch_app():
    """OmniGibson's ``_launch_app`` without UI, viewport, livestream or RTX extensions."""
    import os

    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    import isaacsim  # noqa: F401 - sets ISAAC_PATH/EXP_PATH for the pip install

    import omnigibson as og
    import omnigibson.lazy as lazy
    import omnigibson.utils.backend_utils as backend_utils
    from omnigibson.macros import gm

    config = {"headless": True, "multi_gpu": False}
    if gm.GPU_ID is not None:
        config["active_gpu"] = config["physics_gpu"] = int(gm.GPU_ID)
    if not gm.DEBUG and gm.NO_OMNI_LOGS:
        sys.argv += ["--/log/level=error", "--/log/fileLogLevel=error", "--/log/outputStreamLevel=error"]

    # Same appdata layout as OmniGibson, under OMNIGIBSON_APPDATA_PATH.
    local_appdata = Path(gm.APPDATA_PATH) / "local"
    cache_dir = Path(gm.APPDATA_PATH) / "global" / "cache"
    data_dir = Path(gm.APPDATA_PATH) / "global" / "data"
    for d in (local_appdata, cache_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)
    sys.argv += ["--portable-root", str(local_appdata), f"--/app/tokens/omni_global_cache={cache_dir}",
                 f"--/app/tokens/omni_global_data={data_dir}"]
    # Kit's task pool starts one worker per CPU (96 on the H100 pod) and those workers kept 13-17 cores busy per sim,
    # so six sims filled the pod. ACTIVEMOMA_KIT_THREADS caps the pool; empty keeps Kit's default.
    if kit_threads := os.environ.get("ACTIVEMOMA_KIT_THREADS", "8"):
        sys.argv += [f"--/plugins/carb.tasking.plugin/threadCount={int(kit_threads)}"]

    log.info("Starting physics-only Isaac Sim from %s", KIT_FILE)
    app = lazy.isaacsim.SimulationApp(config, experience=str(KIT_FILE))
    _audit_extensions()
    assert lazy.isaacsim.core.utils.stage.close_stage()
    logging.getLogger().setLevel(logging.WARNING)
    _patch_commands()

    shutdown_stream = lazy.omni.kit.app.get_app().get_shutdown_event_stream()
    shutdown_stream.create_subscription_to_pop(og.cleanup, name="og_cleanup", order=0)
    signal.signal(signal.SIGINT, og.shutdown_handler)
    backend_utils._compute_backend.set_methods_from_backend(
        backend_utils._ComputeNumpyBackend if gm.USE_NUMPY_CONTROLLER_BACKEND else backend_utils._ComputeTorchBackend
    )
    return app


def enabled_extensions() -> list[str]:
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    return sorted(e["name"] for e in manager.get_extensions() if e.get("enabled"))


def _audit_extensions() -> None:
    """Fail fast if any render extension loaded: a GPU without RT cores (A100/H100) cannot run it."""
    loaded = enabled_extensions()
    bad = [name for name in loaded if name.startswith(FORBIDDEN_EXTENSION_PREFIXES)]
    if bad:
        raise RuntimeError(f"physics-only app loaded render extensions {bad}")
    log.info("physics-only app: %d extensions enabled, none render-related", len(loaded))


def _patch_commands() -> None:
    import omni.kit.commands as commands

    original = commands.execute

    def execute(name, *args, **kwargs):
        if name in RENDER_ONLY_COMMANDS:
            return True, None
        return original(name, *args, **kwargs)

    commands.execute = execute


# ---------------------------------------------------------------------- contact sensor


class PhysxContactSensor:
    """``isaacsim.sensors.physics`` contact-sensor interface backed by PhysX contact reports.

    PhysX reports a contact on every step only while both bodies are awake; a body at rest falls asleep and drops
    out of the reports, although it still touches what it lies on. Reading only the last step's report therefore
    made Touching / OnTop false for every object at rest, and with them BDDL goals such as "shoes touching the
    hall tree". So, as the Isaac sensor does, each pair is kept from the step PhysX reports it found until the
    step it reports it lost."""

    def __init__(self) -> None:
        import omni.physx

        self._pairs: dict[tuple[int, int], list[tuple]] = {}  # (actor0, actor1) -> [(position, normal, impulse)]
        self._subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_report)

    def _on_report(self, headers, data) -> None:
        from omni.physx.bindings._physx import ContactEventType

        for h in headers:
            key = (h.actor0, h.actor1) if h.actor0 <= h.actor1 else (h.actor1, h.actor0)
            if h.type == ContactEventType.CONTACT_LOST:
                self._pairs.pop(key, None)
            else:
                self._pairs[key] = [(tuple(c.position), tuple(c.normal), tuple(c.impulse))
                                    for c in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]]

    def get_rigid_body_raw_data(self, prim_path: str) -> list[tuple]:
        from pxr import PhysicsSchemaTools

        import omnigibson as og

        body = PhysicsSchemaTools.sdfPathToInt(prim_path)
        t, dt = og.sim.current_time, og.sim.get_physics_dt()
        return [(t, dt, a0, a1, *c) for (a0, a1), contacts in self._pairs.items() if body in (a0, a1)
                for c in contacts]

    def decode_body_name(self, encoded: int) -> str:
        from pxr import PhysicsSchemaTools

        return str(PhysicsSchemaTools.intToSdfPath(encoded))


def _stub_modules(names: tuple[str, ...]) -> types.ModuleType:
    """Register empty packages for ``names`` (parent first) unless importable already; return the last."""
    for parent, name in zip((None,) + names, names):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        if parent is not None:
            setattr(sys.modules[parent], name.rsplit(".", 1)[1], sys.modules[name])
    return sys.modules[names[-1]]


def _install_contact_sensor() -> None:
    sensor = _stub_modules(("isaacsim.sensors", "isaacsim.sensors.physics", "isaacsim.sensors.physics._sensor"))
    sensor.acquire_contact_sensor_interface = PhysxContactSensor


def _install_replicator_stub() -> None:
    """``omnigibson.utils.deprecated_utils`` imports ``random_colours`` from Replicator at module level."""

    def random_colours(n, enable_random=True, num_channels=3):
        rng = np.random.default_rng(None if enable_random else 0)
        colours = rng.integers(0, 256, size=(n, num_channels))
        if num_channels == 4:
            colours[:, 3] = 255
        return colours

    _stub_modules(("omni.replicator", "omni.replicator.core")).random_colours = random_colours


# ---------------------------------------------------------------------- materials


def _patch_materials() -> None:
    import omnigibson as og
    import omnigibson.lazy as lazy
    import omnigibson.prims.material_prim as material_prim
    from omnigibson.prims.material_prim import MaterialPrim

    def _load(self):
        # CreateAndBindMdlMaterialFromLibrary lives in omni.kit.material.library, which is not loaded.
        from pxr import Sdf, UsdShade

        stage = og.sim.stage
        material = UsdShade.Material.Define(stage, self.prim_path)
        shader = UsdShade.Shader.Define(stage, f"{self.prim_path}/Shader")
        shader.SetSourceAsset(Sdf.AssetPath(self.mdl_name), "mdl")
        shader.SetSourceAssetSubIdentifier(self.mtl_name, "mdl")
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        return material.GetPrim()

    def set_input(self, inp, val):
        # Without the MDL registry, unauthored inputs are created with the type of the value.
        if inp in self.shader_input_names:
            self._shader.GetInput(inp).Set(val)
        else:
            self._shader.CreateInput(inp, material_prim.get_sdf_value_type_name(val)).Set(val)

    def _post_load(self):
        super(MaterialPrim, self)._post_load()
        self.MATERIALS[self.prim_path] = self
        self._shader = lazy.omni.usd.get_shader_from_material(self._prim)
        self._shader_node = None

    def get_input(self, inp):
        value = self._shader.GetInput(inp).Get()
        if value is not None or self._shader_node is None:
            return value
        return self._shader_node.GetInput(inp).GetDefaultValue()

    def shader_default_input_names(self):
        return set() if self._shader_node is None else set(self._shader_node.GetInputNames())

    MaterialPrim._load = _load
    MaterialPrim._post_load = _post_load
    MaterialPrim.get_input = get_input
    MaterialPrim.set_input = set_input
    MaterialPrim.shader_default_input_names = property(shader_default_input_names)

    # A state that changes an object's look (ToggledOn, Frozen, ...) re-tints its materials, comparing the current
    # tint with torch.allclose; unauthored here, the tint reads None and the comparison raised inside env.step (a
    # radio switched on in the middle of a grasp). The cameras do not show OmniGibson's tints, so materials with no
    # tint are left alone.
    from omnigibson.objects.stateful_object import StatefulObject

    update_texture_change = StatefulObject._update_texture_change

    def _update_texture_change(self, object_state):
        if any(material.diffuse_tint is None for material in self.materials):
            return
        update_texture_change(self, object_state)

    StatefulObject._update_texture_change = _update_texture_change


# ---------------------------------------------------------------------- vision sensor


def _patch_vision_sensor() -> None:
    import torch as th

    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.sensors.sensor_base import BaseSensor
    from omnigibson.sensors.vision_sensor import VisionSensor

    from activemoma.envs.simulators.b1k_h100.renderer import FAR, NEAR, StageRenderer

    def _post_load(self):
        BaseSensor._post_load(self)
        self.SENSORS[self.prim_path] = self
        cfg = self._load_config
        self._nvd_resolution = [int(cfg["image_width"]), int(cfg["image_height"])]
        self.focal_length = cfg["focal_length"]
        self.focus_distance = cfg["focus_distance"]
        self.fstop = cfg["fstop"]
        self.horizontal_aperture = cfg["horizontal_aperture"]
        self.set_attribute("clippingRange", lazy.pxr.Gf.Vec2f(*cfg["clipping_range"]))

    def _initialize(self):
        BaseSensor._initialize(self)
        self._annotators = {modality: "nvdiffrast" for modality in self._modalities}

    def _add_modality_to_backend(self, modality):
        self._annotators[modality] = "nvdiffrast"

    def _remove_modality_from_backend(self, modality):
        self._annotators[modality] = None

    def _get_obs(self):
        assert self.initialized, "Cannot grab vision observations without first initializing this VisionSensor!"
        obs, info = BaseSensor._get_obs(self)
        modalities = list(self._modalities)
        # ACTIVEMOMA_NVD_OBS_SHADING=basic keeps what the robot sees in basic shading while ACTIVEMOMA_NVD_SHADING=pbr renders
        # the videos (demos: perception and the skills' behaviour stay as in training and evaluation).
        raw = StageRenderer.get().render(self, [m for m in modalities if m != "camera_params"],
                                         shading=os.environ.get("ACTIVEMOMA_NVD_OBS_SHADING") or None)
        order = (["seg_semantic"] if "seg_semantic" in modalities else []) + [
            m for m in modalities if m != "seg_semantic"
        ]
        on_cpu = og.sim.device == "cpu"
        for modality in order:
            if modality == "camera_params":
                obs[modality] = self.camera_parameters
                continue
            item = raw[modality]
            data = item["data"] if isinstance(item, dict) else item
            if on_cpu:
                arr = data.cpu().numpy()
                obs[modality] = self._preprocess_cpu_obs(arr.astype(np.uint32) if "seg_" in modality else arr, modality)
            else:
                obs[modality] = (data.to(th.int32) if "seg_" in modality else data).to(og.sim.device)
            if "seg_" in modality:
                self._remap_modality(modality, obs, info, item)
        return obs, info

    def _remove(self):
        self.SENSORS.pop(self.prim_path, None)
        for modality in tuple(self.modalities):
            self.remove_modality(modality)
        BaseSensor.remove(self)

    def _resolution(self):
        res = getattr(self, "_nvd_resolution", None)
        return res if res is not None else [int(self._load_config["image_width"]), int(self._load_config["image_height"])]

    def _set_height(self, height):
        self._nvd_resolution = [_resolution(self)[0], int(height)]

    def _set_width(self, width):
        self._nvd_resolution = [int(width), _resolution(self)[1]]

    def _camera_parameters(self):
        width, height = _resolution(self)
        aperture = float(self.horizontal_aperture)
        fx = float(self.focal_length) / aperture * width
        a = (FAR + NEAR) / (NEAR - FAR)
        b = 2.0 * FAR * NEAR / (NEAR - FAR)
        # Row-vector layout, as Replicator reports it; intrinsic_matrix reads P[0,0], P[1,1], P[0,2], P[1,2].
        proj = th.zeros(4, 4)
        proj[0, 0], proj[1, 1], proj[2, 2], proj[2, 3], proj[3, 2] = 2 * fx / width, 2 * fx / height, a, -1.0, b
        world = np.array(lazy.pxr.UsdGeom.XformCache(lazy.pxr.Usd.TimeCode.Default()).GetLocalToWorldTransform(
            og.sim.stage.GetPrimAtPath(self.prim_path)))
        near_far = self.get_attribute("clippingRange")
        return {
            "cameraAperture": th.tensor([aperture, aperture * height / width], dtype=th.float32),
            "cameraApertureOffset": th.zeros(2, dtype=th.float32),
            "cameraFisheyeLensP": th.zeros(2, dtype=th.float32),
            "cameraFisheyeLensS": th.zeros(4, dtype=th.float32),
            "cameraFisheyeMaxFOV": 0.0,
            "cameraFisheyeNominalHeight": 0,
            "cameraFisheyeNominalWidth": 0,
            "cameraFisheyeOpticalCentre": th.zeros(2, dtype=th.float32),
            "cameraFisheyePolynomial": th.zeros(5, dtype=th.float32),
            "cameraFocalLength": float(self.focal_length),
            "cameraFocusDistance": float(self.focus_distance),
            "cameraFStop": float(self.fstop),
            "cameraModel": "pinhole",
            "cameraNearFar": th.tensor(list(near_far), dtype=th.float32),
            "cameraProjection": proj.flatten(),
            "cameraViewTransform": th.from_numpy(np.linalg.inv(world).astype(np.float32)).flatten(),
            "metersPerSceneUnit": 1.0,
            "renderProductResolution": th.tensor([width, height], dtype=th.int32),
        }

    VisionSensor._post_load = _post_load
    VisionSensor._initialize = _initialize
    VisionSensor._add_modality_to_backend = _add_modality_to_backend
    VisionSensor._remove_modality_from_backend = _remove_modality_from_backend
    VisionSensor._get_obs = _get_obs
    VisionSensor.remove = _remove
    VisionSensor.image_height = property(lambda self: _resolution(self)[1], _set_height)
    VisionSensor.image_width = property(lambda self: _resolution(self)[0], _set_width)
    VisionSensor.camera_parameters = property(_camera_parameters)
    VisionSensor.render_product = property(lambda self: None)
    VisionSensor.viewer_visibility = property(lambda self: False, lambda self, visible: None)
    VisionSensor.active_camera_path = property(lambda self: self.prim_path, lambda self, path: None)


# ---------------------------------------------------------------------- planner world model


def _update_obstacles(self, ignore_objects=None):
    """CuRoboMotionGenerator.update_obstacles (OmniGibson 3.7, with the checkout's floor rule) with each collision mesh
    placed by its link's PhysX pose and the mesh's offset from the link in USD, which is static.

    The original placed meshes at their USD poses. PhysX stops writing some bodies' poses back to USD (see
    renderer.StageRenderer._sync_links), so the planner, and every skill's collision check, had cans of soda where an
    earlier episode had left them, up to 3 m from where they were: stances and paths were judged against
    ghost cans, and the base drove into the real ones and into trash cans, which it knocked over in 9 of 25
    exact-state episodes."""
    import torch as th

    import omnigibson as og
    import omnigibson.lazy as lazy
    import omnigibson.utils.transform_utils as T
    from omnigibson.action_primitives.curobo import CuRoboEmbodimentSelection
    from omnigibson.utils.usd_utils import PoseAPI

    obstacles = {"cuboid": None, "sphere": None, "mesh": [], "cylinder": None, "capsule": None}
    robot_transform = T.pose_inv(T.pose2mat(self.robot.root_link.get_position_orientation()))
    if og.sim.floor_plane is not None:
        prim = og.sim.floor_plane.prim.GetChildren()[0]
        m = lazy.curobo.util.usd_helper.get_mesh_attrs(
            prim, cache=self.usd_help._xform_cache, transform=robot_transform.numpy()
        )
        obstacles["mesh"].append(m)
    if ignore_objects is None:  # the checkout's rule: the floors are left out
        ignore_objects = [v for k, v in self.robot.scene._init_objs.items() if "floor" in k]
    for obj in self.robot.scene.objects:
        if obj == self.robot or obj.visual_only or obj in ignore_objects:
            continue
        for link in obj.links.values():
            usd_to_physx = None
            collision_mesh = None
            try:
                for collision_mesh in link.collision_meshes.values():
                    if collision_mesh is None:
                        continue
                    assert collision_mesh.geom_type == "Mesh", (
                        f"collision_mesh {collision_mesh.prim_path} is not a mesh, but a {collision_mesh.geom_type}")
                    if usd_to_physx is None:  # the link's pose in PhysX, against the one USD still has
                        usd_to_physx = T.pose2mat(link.get_position_orientation()) @ T.pose_inv(
                            T.pose2mat(PoseAPI.get_world_pose(link.prim_path)))
                    pose = robot_transform @ usd_to_physx @ T.pose2mat(collision_mesh.get_position_orientation())
                    pos, orn = T.mat2pose(pose)
                    orn = orn[[3, 0, 1, 2]]  # xyzw -> wxyz
                    obstacles["mesh"].append(lazy.curobo.geom.types.Mesh(
                        name=collision_mesh.prim_path,
                        pose=th.cat([pos, orn]).tolist(),
                        vertices=collision_mesh.points.numpy(),
                        faces=collision_mesh.faces.numpy(),
                        scale=collision_mesh.get_world_scale().numpy(),
                    ))
            except Exception as e:  # noqa: BLE001 - as the original: skip the mesh, keep the rest
                print(f"Error adding obstacle {getattr(collision_mesh, 'prim_path', link.prim_path)} to world collision "
                      f"checker: {e}")
                continue
    world = lazy.curobo.geom.types.WorldConfig(**obstacles).get_collision_check_world()
    self.mg[CuRoboEmbodimentSelection.DEFAULT].update_world(world)


def _patch_curobo_obstacles() -> None:
    from omnigibson.action_primitives.curobo import CuRoboMotionGenerator

    CuRoboMotionGenerator.update_obstacles = _update_obstacles


# ---------------------------------------------------------------------- entry point

_APPLIED = False


def apply() -> None:
    """Install every patch. Call after importing omnigibson and before the first og.Environment."""
    global _APPLIED
    if _APPLIED:
        return
    import omnigibson as og
    import omnigibson.simulator as og_simulator
    from omnigibson.macros import gm

    if og.app is not None:
        raise RuntimeError("enable physics-only mode before Isaac Sim is launched (og.app already exists)")
    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = False
    gm.ENABLE_HQ_RENDERING = False
    gm.REMOTE_STREAMING = None

    og_simulator._launch_app = _launch_app
    _install_contact_sensor()
    _install_replicator_stub()
    _patch_materials()
    _patch_vision_sensor()
    _patch_curobo_obstacles()
    _APPLIED = True
    log.info("OmniGibson physics-only mode enabled (nvdiffrast cameras)")
