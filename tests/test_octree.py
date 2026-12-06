import math
import random
import unittest

from cmlibs.maths.octree import Octree, VolumeOctree
from cmlibs.maths.vectorops import add, cross, dot, mult, normalize, sub


class _Triangle:

    def __init__(self, identifier, pts):
        self._identifier = identifier
        self._pts = pts

    def identifier(self):
        return self._identifier

    def points(self):
        return self._pts

    def distance(self, pt, tol):
        # Distance from pt to the plane, if pt projects inside the triangle.
        a, b, c = self._pts
        n = normalize(cross(sub(b, a), sub(c, a)))
        d = dot(sub(pt, a), n)
        q = sub(pt, mult(n, d))
        for p0, p1 in ((a, b), (b, c), (c, a)):
            if dot(cross(sub(p1, p0), sub(q, p0)), n) < 0.0:
                return math.inf
        return math.fabs(d)


class OctTreeTestCase(unittest.TestCase):

    def test_oct_tree_1(self):
        pts = [[0.5002720342505129, 0.049999999999999996, -0.08501700857389402],
               [0.2645697738549972, -0.35824829046386303, 0.2483163247594392]]

        o = Octree()
        o.insert_object_at_coordinates(pts[0], 1)
        o.insert_object_at_coordinates(pts[1], 2)

        self.assertEqual(1, o.find_object_by_coordinates(pts[0]))
        self.assertEqual(2, o.find_object_by_coordinates(pts[1]))

    def test_oct_tree_2(self):
        pts = [[-0.2934372873144786, -0.40824829046386296, -0.08501700857389399],
               [-0.30539112847838207, -0.47895555285030167, -0.15471008125537822],
               [-0.24765910625478924, -0.4789555528487444, -0.23635549006530096],
               [-0.17796723347655352, -0.40824829046386296, -0.24831632475943927],
               [-0.16601339231265005, -0.3375410280774243, -0.178623252077955],
               [-0.22374541453624286, -0.33754102807898145, -0.09697784326803233],
               [0.17796723347655338, -0.408248290463863, 0.2483163247594392],
               [0.24765910625759371, -0.47895555285030167, 0.2363554900632418],
               [0.3053911284793884, -0.4789555528487444, 0.15471008125204752],
               [0.29343728731447843, -0.408248290463863, 0.08501700857389394],
               [0.22374541453343808, -0.3375410280774243, 0.09697784327009142],
               [0.16601339231164347, -0.33754102807898156, 0.17862325208128554]]

        o = Octree()
        for i, pt in enumerate(pts):
            o.insert_object_at_coordinates(pt, i + 1)

        for i, pt in enumerate(pts):
            self.assertEqual(i + 1, o.find_object_by_coordinates(pt))

        nd1 = [[-0.04936372890878149, -0.08550048652106605, -0.03490542745605377],
               [0.027648784957331453, -0.04277813171414004, -0.0914935840944021],
               [0.07704471667898151, 0.04277813171695018, -0.05656538580855996],
               [0.04936372890878152, 0.08550048652106605, 0.03490542745605376],
               [-0.027648784957331436, 0.04277813171413982, 0.09149358409440221],
               [-0.07704471667898151, -0.042778131716949955, 0.05656538580856002],
               [0.04936372890878148, -0.08550048652106605, 0.03490542745605377],
               [0.07704471667850743, -0.04277813171413998, -0.05656538581133083],
               [0.027648784954560728, 0.04277813171695016, -0.09149358409392554],
               [-0.04936372890878149, 0.0855004865210661, -0.03490542745605379],
               [-0.07704471667850739, 0.04277813171413971, 0.05656538581133116],
               [-0.027648784954560936, -0.04277813171694988, 0.09149358409392555]]

        self.assertIsNone(o.find_object_by_coordinates(nd1[0]))
        self.assertEqual(11, o.find_nearest_object_by_coordinates([0.22374541453343808, -0.337541028078, 0.09697784327009142]))
        self.assertEqual(6, o.find_nearest_object_by_coordinates([-0.22374541453343808, -0.337541028078, -0.09697784327009142]))

    def test_oct_tree_insert_existing(self):
        pts = [[0.5002720342505129, 0.049999999999999996, -0.08501700857389402],
               [0.2645697738549972, -0.35824829046386303, 0.2483163247594392]]

        o = Octree()
        o.insert_object_at_coordinates(pts[0], 1)
        o.insert_object_at_coordinates(pts[1], 2)

        self.assertEqual(1, o.find_object_by_coordinates(pts[0]))
        self.assertEqual(2, o.find_object_by_coordinates(pts[1]))

        o.insert_object_at_coordinates(pts[1], 3)

        self.assertEqual(3, o.find_object_by_coordinates(pts[1]))

    def test_oct_tree_nearest(self):
        pts = [[0.5002720342505129, 0.049999999999999996, -0.08501700857389402],
               [0.2645697738549972, -0.35824829046386303, 0.2483163247594392]]
        find_pts = [[0.5002720342506, 0.049999999999999996, -0.08501700857389402],
                    [0.2645697738549972, -0.35824829046386303, 0.24831632475944]]

        o = Octree()
        o.insert_object_at_coordinates(pts[0], 1)
        o.insert_object_at_coordinates(pts[1], 2)

        self.assertEqual(1, o.find_nearest_object_by_coordinates(find_pts[0]))
        self.assertEqual(2, o.find_nearest_object_by_coordinates(find_pts[1]))


class VolumeOctreeTestCase(unittest.TestCase):

    def test_point_across_octant_boundary(self):
        # Triangle lies entirely in the x < 0.5 octants, query point is just across x = 0.5.
        o = VolumeOctree([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], tolerance=0.1, max_objects=0)
        t = _Triangle(1, [[0.2, 0.2, 0.2], [0.45, 0.2, 0.2], [0.45, 0.45, 0.2]])
        o.insert_object(t)
        self.assertIs(t, o.find_object([0.44, 0.3, 0.25]))
        self.assertIsNone(o.find_object([0.44, 0.3, 0.35]))

    def test_triangle_passing_through_octant_without_vertex(self):
        # No vertex in the (x >= 0.5, y >= 0.5) octant, but the triangle passes through it.
        o = VolumeOctree([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], tolerance=0.01)
        t = _Triangle(1, [[0.0, 0.9, 0.2], [0.9, 0.0, 0.2], [1.0, 1.0, 0.2]])
        o.insert_object(t)
        self.assertIs(t, o.find_object([0.8, 0.8, 0.205]))

    def test_nearest_object(self):
        o = VolumeOctree([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], tolerance=0.2)
        far = _Triangle(1, [[0.1, 0.1, 0.5], [0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
        near = _Triangle(2, [[0.1, 0.1, 0.6], [0.9, 0.1, 0.6], [0.1, 0.9, 0.6]])
        o.insert_object(far)
        o.insert_object(near)
        self.assertIs(near, o.find_object([0.2, 0.2, 0.58]))
        self.assertIs(far, o.find_object([0.2, 0.2, 0.52]))
        self.assertEqual([near, far], o.find_objects([0.2, 0.2, 0.57]))

    def test_object_outside_bounding_box(self):
        o = VolumeOctree([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], tolerance=0.1)
        t = _Triangle(1, [[2.0, 2.0, 2.0], [3.0, 2.0, 2.0], [2.0, 3.0, 2.0]])
        o.insert_object(t)
        self.assertIs(t, o.find_object([2.2, 2.2, 2.05]))

    def test_objects_crossing_dividing_planes_do_not_pile_up(self):
        # A grid of small triangles in the plane z = 0.5, which is the octree's dividing plane, so every
        # triangle crosses it. A query should only have to look at the triangles near the point.
        o = VolumeOctree([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], tolerance=0.001)
        n = 50
        for i in range(n):
            for j in range(n):
                x, y = i / n, j / n
                o.insert_object(_Triangle(i * n + j, [[x, y, 0.49], [x + 0.02, y, 0.51], [x, y + 0.02, 0.5]]))

        # Number of entries the search scans: those in the leaf containing the point.
        x = [0.501, 0.501, 0.5]
        node = o
        while node._children is not None:
            node = node._children[node._child_index_lookup(x)]
        self.assertLess(len(node._objects), 50)
        # A point on the triangle starting at (0.5, 0.5).
        self.assertEqual(25 * n + 25, o.find_object([0.505, 0.505, 0.4975]).identifier())

    def test_matches_brute_force(self):
        rng = random.Random(1234)
        tol = 0.02
        triangles = []
        for i in range(500):
            a = [rng.random() for _ in range(3)]
            triangles.append(_Triangle(i, [a, add(a, [rng.uniform(-0.1, 0.1) for _ in range(3)]),
                                           add(a, [rng.uniform(-0.1, 0.1) for _ in range(3)])]))
        o = VolumeOctree([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], tolerance=tol)
        for t in triangles:
            o.insert_object(t)

        for _ in range(2000):
            x = [rng.random() for _ in range(3)]
            distances = [t.distance(x, tol) for t in triangles]
            expected = min(range(len(triangles)), key=lambda k: distances[k])
            found = o.find_object(x)
            if distances[expected] < tol:
                self.assertIsNotNone(found)
                self.assertAlmostEqual(distances[expected], found.distance(x, tol))
            else:
                self.assertIsNone(found)


if __name__ == "__main__":
    unittest.main()
