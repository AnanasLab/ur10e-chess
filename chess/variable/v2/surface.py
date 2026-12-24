def seat_fasteners(center, n):
    """Seat floating decorative screw heads flush with the measured tabletop."""
    import bpy
    from mathutils import Vector

    o = bpy.data.objects["central_frame_fasteners"]
    inv = o.matrix_world.inverted()
    normal = Vector(n)
    origin = Vector(center)
    for vertex in o.data.vertices:
        p = o.matrix_world @ vertex.co
        vertex.co = inv @ (p - normal * ((p - origin).dot(normal) + 0.0001))
    o.data.update()
    bpy.context.view_layer.update()


def rail_poses(center, n):
    import bpy, numpy as np
    from mathutils import Vector, Matrix

    parts = [
        o
        for o in bpy.context.scene.objects
        if o.name.startswith(("table_mid_frame", "table_x_rail_1", "table_y_rail_1"))
    ]
    # Fit the common top face of the frame, then seat it below the scattering surface.
    top = []
    for o in parts:
        if "slot" in o.name:
            continue
        for p in o.data.polygons:
            normal = o.matrix_world.to_3x3() @ p.normal
            if (
                normal.normalized().dot(Vector(n)) > 0.999
                and (o.matrix_world @ p.center - Vector(center)).dot(Vector(n)) > -0.012
            ):
                top.extend(
                    tuple(o.matrix_world @ o.data.vertices[i].co) for i in p.vertices
                )
    v = np.unique(top, axis=0)
    axis = np.linalg.svd(v - v.mean(0))[2][-1]
    if axis @ n < 0:
        axis = -axis
    R = Vector(axis).rotation_difference(Vector(n)).to_matrix().to_4x4()
    T = Matrix.Translation(Vector(center)) @ R @ Matrix.Translation(-Vector(center))
    height = max(
        (T @ o.matrix_world @ p.co - Vector(center)).dot(Vector(n))
        for o in parts
        for p in o.data.vertices
    )
    T = Matrix.Translation(Vector(n) * (-0.00705 - height)) @ T
    return [(o, o.matrix_world.copy(), T @ o.matrix_world) for o in parts]
