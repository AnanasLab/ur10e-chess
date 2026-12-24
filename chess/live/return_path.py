"""Plan from measured encoders. No previous game, trajectory or IK branch required."""
import math
import numpy as np
from hardware import Plan, load, pads, parts, fk, transform, R, limits, check
from basketball_policy.model import vec
from table_depth import Heights
from speed import JOINT_LIMIT, COMMAND_SPEED, ACCELERATION


class ReturnPlanner(Plan):
    def __init__(self, scan=None):
        super().__init__()
        table = next(x for x in load("world.json") if x["name"] == "working_surface")
        self.center = np.array(table["p"])
        self.axes = R.from_quat(table["q"]).as_matrix()
        self.normal = self.axes[:, 2]
        self.half = np.array(table["size"]) / 2
        self.grid = Heights(self.center, self.axes, self.half)
        self.grid.finish()
        self.scan = scan

    def depth(self, points):
        depth = self.grid.depth(points)
        if depth > 0 and self.scan is not None:
            # Acquire once, only if unseen space affects this return.
            self.scan(self.grid)
            self.scan = None
            self.grid.finish()
            return self.grid.depth(points)
        return depth

    def check_table(self, name, points, phase):
        if name == "base_link":
            return
        if phase == "clear_table" and name in parts:
            return
        check(self.depth(points) < 1e-7, f"{name} пересекает объём шахматных фигур")

    def escape(self, q):
        f = fk(q)[0]
        depth = max(self.depth(transform(f @ m, self.scene.shapes[k][1]))
                    for k, m in pads(self.pre).items() if k in parts)
        if depth <= 1e-7:
            return []
        # Keep the entire gripper orientation and aperture fixed during extraction.
        goal = self.tcp(q).copy()
        goal[:3, 3] += (depth + .005) * self.normal
        edge = self.edge(q, goal, "clear_table")
        edge["speed"] = min(edge["speed"], .045)
        edge["accel"] = min(edge["accel"], .18)
        edge["seconds"] = (depth + .005) / edge["speed"] + edge["speed"] / edge["accel"]
        return [edge]

    def joint_edge(self, a, b):
        # UR movej with zero blend traverses a line in joint coordinates.
        length = np.linalg.norm(b-a)
        n = max(2, math.ceil(length / .003))
        qs = np.linspace(a, b, n+1)
        clearance = min(self.sample(q, "joint_return") for q in qs)
        xyz = np.array([self.tcp(q)[:3,3] for q in qs])
        gain = max(np.linalg.norm(np.diff(xyz,axis=0),axis=1)) * n / max(length,1e-9)
        # Bound both the leading joint and TCP even on a curved TCP path.
        lead = np.max(abs(b-a))
        scale = lead / max(length,1e-9) / max(gain,.01)
        v = min(.7*JOINT_LIMIT, .75*min(COMMAND_SPEED,.282)*scale)
        acc = min(.45, .6*min(ACCELERATION,.60)*scale)
        check(v > 0 and acc > 0, "empty joint edge")
        return dict(phase="joint_return", q=qs, start=vec(self.tcp(a)), goal=vec(self.tcp(b)),
                    clearance=clearance, speed=v, accel=acc, seconds=lead/v+v/acc)

    def collision_free(self, a, b):
        # Coarse search only. Every accepted segment is rebuilt densely.
        try:
            for q in np.linspace(a,b,1+max(1,math.ceil(np.linalg.norm(b-a)/.025)))[1:]:
                self.sample(q,"joint_return")
            return True
        except ValueError:
            return False

    def detour(self, start, watch):
        rng = np.random.default_rng(42)
        trees = [[(start,[start])],[(self.q,[self.q])]]

        def extend(tree, target):
            q, path = min(tree,key=lambda node: np.linalg.norm(node[0]-target))
            dist = np.linalg.norm(target-q)
            end = target if dist <= .30 else q + (target-q)*(.30/dist)
            if not self.collision_free(q,end):
                return None
            if dist < 1e-9:
                return path
            path = path+[end]
            tree.append((end,path))
            return path

        for i in range(500):
            watch()
            left,right = trees if i%2 == 0 else trees[::-1]
            target = (rng.uniform(limits[:,0]+.031,limits[:,1]-.031) if i%5 == 0
                      else start+rng.random()*(self.q-start)+rng.normal(0,.65,6))
            path = extend(left,target)
            if path is None:
                continue
            while True:
                watch()
                other = extend(right,path[-1])
                if other is None:
                    break
                if np.linalg.norm(other[-1]-path[-1]) > 1e-8:
                    continue
                route = path+other[-2::-1] if len(other)>1 else path
                if i%2:
                    route.reverse()
                result = []
                index = 0
                while index < len(route)-1:
                    for j in range(len(route)-1,index,-1):
                        if not self.collision_free(route[index],route[j]):
                            continue
                        try:
                            edge = self.joint_edge(route[index],route[j])
                        except ValueError:
                            continue
                        result.append(edge)
                        index = j
                        break
                    else:
                        break
                if index == len(route)-1:
                    return result
                break
        raise ValueError("Не найден свободный путь к обзорной позе")

    def route(self, q, pre, watch=lambda: None):
        self.pre = int(pre)
        q = np.asarray(q,dtype=float)
        check(q.shape == (6,) and np.all(np.isfinite(q)), "invalid encoders")
        if np.max(abs(q-self.q)) < .002:
            return []
        path = self.escape(q)
        if path:
            q = path[-1]["q"][-1]
        self.sample(q,"joint_return")
        self.sample(self.q,"joint_return")
        watch()
        try:
            direct = self.edge(q,self.home,"return")
            if np.max(abs(direct["q"][-1]-self.q)) < .001:
                return path+[direct]
        except (ValueError, np.linalg.LinAlgError):
            pass
        try:
            return path+[self.joint_edge(q,self.q)]
        except ValueError:
            return path+self.detour(q,watch)
