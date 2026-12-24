"""Equivalent interval tests, vectorised across body pairs. Offline only."""

from shorter import *


class Batch(Plan):
    @lru_cache(maxsize=4096)
    def forward(self, key):
        return fk(np.asarray(key))

    def tcp(self, q):
        return self.forward(tuple(q))[0] @ self.offset

    def sample(self, q, phase):
        if phase in ("joint_return", "clear_table", "return"):
            return super().sample(q, phase)
        f, frames, j = self.forward(tuple(q))
        check(
            np.all((q > limits[:, 0] + 0.03) & (q < limits[:, 1] - 0.03))
            and np.linalg.svd(j, compute_uv=False)[-1] > 0.032,
            "joint range or singularity",
        )
        poses = dict(zip(arm, frames))
        poses.update({k: f @ v for k, v in pads(self.pre).items() if k in parts})
        poses.update(spacer=f, camera=f, bracket=f, shoulder_camera=frames[1])
        keys = list(poses)
        bounds = [transform(m, self.scene.shapes[k][1]) for k, m in poses.items()]
        lo = np.array([p.min(0) for p in bounds])
        hi = np.array([p.max(0) for p in bounds])
        groups = np.array(
            [
                arm.index(k) if k in arm else 1 if k == "shoulder_camera" else 7
                for k in keys
            ]
        )
        near = np.all(
            (self.scene.lo[None, :, :] < hi[:, None, :] + 0.06)
            & (self.scene.hi[None, :, :] > lo[:, None, :] - 0.06),
            axis=2,
        )
        near[keys.index("base_link")] = False
        pairs = np.tril(abs(groups[:, None] - groups[None, :]) > 1, -1)
        pairs &= np.all(
            (lo[:, None, :] <= hi[None, :, :] + 0.012)
            & (hi[:, None, :] >= lo[None, :, :] - 0.012),
            axis=2,
        )
        objects = {}

        def body(i):
            if i not in objects:
                k = keys[i]
                objects[i] = obj(self.scene.shapes[k][0], poses[k])
            return objects[i]

        best = 0.06
        for i, n in zip(*np.nonzero(near)):
            name, b, _ = self.scene.world[n]
            d = dist(body(i), b)
            check(d >= WORLD_MARGIN - 1e-6, f"{keys[i]}/{name} {d*1000:.1f} mm")
            best = min(best, d)
        for i, n in zip(*np.nonzero(pairs)):
            d = dist(body(i), body(n))
            check(d >= 0.010, f"self {keys[i]}/{keys[n]}")
            best = min(best, d)
        return best
