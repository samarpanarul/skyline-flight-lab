"""Parametric turbofan engine model built in Blender (bpy).

Dimensions are illustrative, in metres, scaled to a ~2.5 m fan diameter class engine.
Shapes follow the typical layout of a high-bypass turbofan (fan, nacelle, core, exhaust).
This is a visual model for demonstration, not an engineering-accurate CAD drawing.

Run:  blender -b --factory-startup --python build_turbofan.py -- <out_dir> [samples]
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = Path(argv[0]) if argv else Path(__file__).resolve().parent / "out"
SAMPLES = int(argv[1]) if len(argv) > 1 else 96
OUT.mkdir(parents=True, exist_ok=True)

# ---- parameters (metres) -------------------------------------------------
FAN_BLADES = 22
FAN_R = 1.02           # fan tip radius (must fit inside the intake)
FAN_Z = 0.50           # axial position of the fan face along the nacelle
NACELLE_R = 1.45       # nacelle maximum outer radius
NACELLE_LEN = 3.2
HUB_R = 0.32
CORE_R = 0.62
COMPRESSOR_STAGES = 3
TURBINE_STAGES = 2


# ---- scene reset ---------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def mat(name, color, metallic=0.0, rough=0.5, emission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    return m


M_NACELLE = mat("Nacelle composite", (0.22, 0.24, 0.27), metallic=0.0, rough=0.45)
M_INLET = mat("Inlet lip", (0.75, 0.76, 0.78), metallic=1.0, rough=0.25)
M_TITAN = mat("Titanium fan", (0.55, 0.56, 0.6), metallic=1.0, rough=0.28)
M_SPINNER = mat("Spinner", (0.9, 0.9, 0.92), metallic=1.0, rough=0.2)
M_CORE = mat("Core casing", (0.4, 0.38, 0.36), metallic=1.0, rough=0.4)
M_EXHAUST = mat("Exhaust", (0.3, 0.27, 0.25), metallic=1.0, rough=0.5)
M_BLADE_HOT = mat("Turbine blade", (0.6, 0.45, 0.25), metallic=1.0, rough=0.35)


def link(obj, material=None):
    scene.collection.objects.link(obj)
    if material:
        obj.data.materials.append(material)
    return obj


def revolve(name, profile, material, smooth=True):
    """Revolve a 2D profile (list of (radius, z)) around the Z axis."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    verts = [bm.verts.new((r, 0.0, z)) for r, z in profile]
    bm.verts.ensure_lookup_table()
    edges = []
    for i in range(len(verts) - 1):
        edges.append(bm.edges.new((verts[i], verts[i + 1])))
    bmesh.ops.spin(
        bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1),
        angle=math.tau, steps=96, use_merge=False,
    )
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    link(obj, material)
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    return obj


def cylinder(name, radius, z0, z1, material, segments=64):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=segments, radius=radius, depth=z1 - z0, location=(0, 0, (z0 + z1) / 2))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(material)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


# ---- nacelle (outer skin + inner lip as one closed shell) ---------------
# Profile runs from intake lip (outer) down to the exhaust, then back up the inside.
outer = [
    (0.78, 0.00), (0.90, 0.10), (1.10, 0.25), (NACELLE_R, 0.55),
    (NACELLE_R, 2.2), (1.36, 2.65), (1.20, 2.95), (1.00, NACELLE_LEN),
]
inner = [
    (1.00, NACELLE_LEN - 0.02), (1.14, 2.90), (1.28, 2.50), (1.30, 2.00),
    (1.22, 1.10), (1.12, 0.60), (1.02, 0.25), (0.94, 0.08),
]
nacelle_profile = outer + inner
nacelle = revolve("Nacelle", nacelle_profile, M_NACELLE)
# intake lip gets its own polished metal ring
lip = revolve("Intake lip", [(0.78, 0.00), (0.90, 0.10), (1.10, 0.25), (1.20, 0.38), (1.12, 0.36), (0.94, 0.08)], M_INLET)

# ---- spinner (nose cone) -------------------------------------------------
spinner = revolve("Spinner", [(0.0, FAN_Z + 0.34), (0.16, FAN_Z + 0.26), (0.26, FAN_Z + 0.12), (HUB_R, FAN_Z), (0.0, FAN_Z)], M_SPINNER)

# ---- fan disk, hub and blades --------------------------------------------
fan_hub = cylinder("Fan hub", HUB_R, FAN_Z - 0.06, FAN_Z + 0.06, M_TITAN)
bpy.ops.mesh.primitive_cube_add(size=1.0)
blade_proto = bpy.context.active_object
blade_proto.name = "Fan blade"
blade_proto.data.materials.append(M_TITAN)
blade_proto.scale = (0.025, 0.30, FAN_R - HUB_R)   # thin in x, chord along y, span along z
blade_proto.location = (0, 0, 0)
blade_proto.data.transform(blade_proto.matrix_world)  # bake transform into mesh
blade_proto.matrix_world.identity()
blade_proto.location = (0, 0, 0)
blade_proto.scale = (1, 1, 1)
for i in range(FAN_BLADES):
    b = bpy.data.objects.new(f"Fan blade {i}", blade_proto.data)
    scene.collection.objects.link(b)
    span_center = (HUB_R + FAN_R) / 2
    angle = math.tau * i / FAN_BLADES
    b.location = (span_center * math.cos(angle), span_center * math.sin(angle), FAN_Z)
    b.rotation_euler = (0, math.radians(-35), angle)   # blade pitch twist
bpy.data.objects.remove(blade_proto, do_unlink=True)

# ---- core: casing, combustor, compressor and turbine rotors --------------
core_casing = revolve("Core casing", [
    (CORE_R, 0.45), (CORE_R + 0.02, 0.9), (0.55, 1.9), (0.50, 2.6), (0.42, 3.0),
], M_CORE)
combustor = revolve("Combustor", [
    (0.0, 0.0), (0.50, 0.0), (0.54, 0.45), (0.58, 0.9), (0.56, 1.3), (0.50, 1.4), (0.0, 1.4)
], M_CORE)

def blade_row(z, count, r0, r1, height, material, pitch_deg, prefix):
    proto_mesh = bpy.data.meshes.new(prefix + " proto")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(0.012, (r1 - r0) * 0.25, height), verts=bm.verts)
    bm.to_mesh(proto_mesh)
    bm.free()
    proto_mesh.materials.append(material)
    for i in range(count):
        angle = math.tau * i / count
        mid = (r0 + r1) / 2
        ob = bpy.data.objects.new(f"{prefix} {i}", proto_mesh)
        scene.collection.objects.link(ob)
        ob.location = (mid * math.cos(angle), mid * math.sin(angle), z)
        ob.rotation_euler = (0, math.radians(pitch_deg), angle)


for s in range(COMPRESSOR_STAGES):
    z = 1.0 + s * 0.22
    cylinder(f"HPC disk {s}", CORE_R * 0.7, z - 0.03, z + 0.03, M_CORE)
    blade_row(z + 0.05, 38 - s * 4, CORE_R * 0.7, CORE_R * 0.98, 0.13, M_TITAN, -28, f"HPC blade {s}")

for s in range(TURBINE_STAGES):
    z = 1.7 + s * 0.3
    cylinder(f"HPT disk {s}", 0.5, z - 0.04, z + 0.04, M_CORE)
    blade_row(z + 0.07, 60 - s * 10, 0.5, 0.72, 0.15, M_BLADE_HOT, 35, f"HPT blade {s}")

# exhaust centre plug and cone
exhaust_plug = revolve("Exhaust plug", [
    (0.0, 2.95), (0.30, 2.85), (0.42, 2.60), (0.46, 2.45), (0.40, 2.40), (0.0, 2.4)
], M_EXHAUST)

# pylon (mount), simple wedge over the top of the nacelle
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 1.8))
pylon = bpy.context.active_object
pylon.name = "Pylon"
pylon.scale = (0.30, 1.4, 1.2)
pylon.location = (0, 0, 2.1 + 0.6)
pylon.data.materials.append(M_NACELLE)
bpy.context.view_layer.objects.active = pylon

# ---- engine axis: lay the assembly horizontally (along X) -----------------
root = bpy.data.objects.new("Turbofan", None)
scene.collection.objects.link(root)
for ob in scene.objects:
    if ob is not root and ob.parent is None:
        ob.parent = root
root.rotation_euler = (0, math.radians(90), 0)   # point the Z axis along X
root.location = (0, 0, 0)

# ---- lights, ground and camera -------------------------------------------
bpy.ops.object.light_add(type="SUN", location=(0, 0, 0))
sun = bpy.context.active_object
sun.data.energy = 3.5
sun.rotation_euler = (math.radians(55), math.radians(10), math.radians(35))

bpy.ops.object.light_add(type="AREA", location=(-3.5, -4.0, 3.0))
key = bpy.context.active_object
key.data.energy = 900
key.data.size = 4.0
key.rotation_euler = (math.radians(60), 0, math.radians(-35))

bpy.ops.object.light_add(type="AREA", location=(4.0, 3.0, 1.5))
fill = bpy.context.active_object
fill.data.energy = 300
fill.data.size = 5.0
fill.rotation_euler = (math.radians(70), 0, math.radians(140))

world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.55, 0.6, 0.66, 1.0)
bg.inputs["Strength"].default_value = 0.6

bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -1.6))
floor = bpy.context.active_object
floor.data.materials.append(mat("Floor", (0.35, 0.36, 0.38), rough=0.8))

bpy.ops.object.camera_add(location=(-5.5, -7.5, 2.8))
cam = bpy.context.active_object
target = Vector((1.5, 0, 0.0))
direction = target - cam.location
cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam
cam.data.lens = 55

# ---- render settings (Cycles, CPU) ----------------------------------------
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.render.resolution_x = 1600
scene.render.resolution_y = 1000
scene.render.film_transparent = False
scene.render.image_settings.file_format = "PNG"

scene.render.filepath = str(OUT / "turbofan_perspective.png")
bpy.ops.render.render(write_still=True)

# ---- export a 3D file others can open ------------------------------------
bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.gltf(filepath=str(OUT / "turbofan.glb"), export_format="GLB", use_selection=True)
print("DONE", OUT)
