"""
Octree for searching for objects by coordinates
"""
import math

from cmlibs.maths.vectorops import sub, dot, add, div


class Octree:
    """
    Octree for searching for objects by coordinates.
    """

    def __init__(self, tolerance=None):
        """
        :param tolerance: If supplied, tolerance to use, or None to compute as 1.0E-12.
        """
        self._tolerance = 1.0E-12 if tolerance is None else tolerance
        self._coordinates = None
        # Octree is either leaf with _object, or has 2**self._dimension children
        self._object = None
        # exactly 2^self._dimension children, cycling in lowest x index fastest
        self._children = None

    def _location_match(self, x):
        return all([math.fabs(x[i] - self._coordinates[i]) < self._tolerance for i in range(3)])

    def _child_index_lookup(self, x):
        switch = [0 if x[i] < self._coordinates[i] else 1 for i in range(3)]
        return switch[0] + 2 * switch[1] + 4 * switch[2]

    def _sq_distance(self, x):
        diff = sub(x, self._coordinates)
        return dot(diff, diff)

    def _find_object_by_coordinates(self, x, nearest=False):
        """
        Find the closest existing object with |x - ox| < tolerance.
        :param x: 3 coordinates in a list.
        :return: nearest distance, nearest object or None, None if none found.
        """
        if self._coordinates is not None and self._location_match(x):
            return 0.0, self._object

        if not nearest and self._children is None:
            return None, None

        if nearest and self._coordinates is None:
            return math.inf, None

        if nearest and self._children is None:
            return 0.0, self._object

        index = self._child_index_lookup(x)
        sq_distance_, object_ = self._children[index]._find_object_by_coordinates(x, nearest)

        if nearest:
            sq_distance = self._sq_distance(x)
            if sq_distance_ < sq_distance:
                return sq_distance_, object_
            else:
                return sq_distance, self._object

        return None, object_

    def tolerance(self):
        return self._tolerance

    def find_object_by_coordinates(self, x):
        """
        Find the closest existing object with |x - ox| < tolerance.
        :param x: 3 coordinates in a list.
        :return: nearest object or None if not found.
        """
        distance, nearest_object = self._find_object_by_coordinates(x)
        return nearest_object

    def find_nearest_object_by_coordinates(self, x):
        distance, nearest_object = self._find_object_by_coordinates(x, True)
        return nearest_object

    def insert_object_at_coordinates(self, x, obj):
        """
        Add object at coordinates to octree.

        :param x: 3 coordinates in a list.
        :param obj: object to store with coordinates.
        """
        if self._coordinates is None:
            self._coordinates = x
            self._object = obj
        else:
            if self._location_match(x):
                self._object = obj
            else:
                index = self._child_index_lookup(x)
                if self._children is None:
                    self._children = [Octree() for _ in range(8)]

                self._children[index].insert_object_at_coordinates(x, obj)

    def __repr__(self):
        if self._children is None:
            return f'\tleaf {self._coordinates}\n'

        return f'{self._coordinates} - \n' + ''.join([f'{c}' for c in self._children])


class VolumeOctreeObject:
    """
    Interface object for the volume octree.
    This class defines the required interface for objects
    given to the VolumeOctree.

    It is not required that you use this object directly.
    It is required that any objects added to the volume octree
    follow this interface.
    """

    def __init__(self, data_object):
        self._data_object = data_object

    def identifier(self):
        return self._data_object.identifier()

    def points(self):
        return self._data_object.points()

    def distance(self, pt, tol):
        return self._data_object.distance(pt, tol)


class VolumeOctree:
    """
    An octree for managing objects with a volume, e.g. triangles or element bounding boxes.

    Each object is indexed by its axis-aligned bounding box expanded by the tolerance, and a
    reference to it is stored in every leaf that the expanded box overlaps. Any object within
    tolerance of a query point therefore has a reference in the single leaf containing the
    point, so a search only has to look in that leaf.

    Cells are divided by the planes through their centres only, so the outer cells extend
    without limit and objects or points outside the bounding box are still found.

    Objects must provide points() returning a list of coordinates whose bounding box contains
    the object, and distance(pt, tol) returning the distance from pt to the object.
    """

    def __init__(self, bounding_box, tolerance=1e-08, depth=0, max_depth=10, max_objects=16):
        """
        :param bounding_box: [minimum, maximum] coordinates of the region to subdivide.
        :param tolerance: Distance within which a point is considered to be on an object.
        :param depth: Depth of this node in the tree, 0 for the root.
        :param max_depth: Maximum depth of the tree.
        :param max_objects: Number of objects a leaf holds before it is subdivided.
        """
        self._bounding_box = [list(bounding_box[0]), list(bounding_box[1])]
        self._centre = div(add(self._bounding_box[0], self._bounding_box[1]), 2)
        self._tolerance = tolerance
        self._depth = depth
        self._max_depth = max_depth
        self._max_objects = max_objects
        # Leaf only: list of (minimum, maximum, object) with the expanded object bounding box.
        self._objects = []
        # None while a leaf, otherwise a list of the 2**dimension children.
        self._children = None
        # Set when subdividing would mostly copy the same objects into every child.
        self._can_split = True

    def _child_index_lookup(self, x):
        return sum(1 << i for i, c_i in enumerate(self._centre) if x[i] >= c_i)

    def _sub_bounding_box(self, index):
        minimum = [self._centre[i] if index & (1 << i) else self._bounding_box[0][i] for i in range(len(self._centre))]
        maximum = [self._bounding_box[1][i] if index & (1 << i) else self._centre[i] for i in range(len(self._centre))]
        return [minimum, maximum]

    def _overlapping_child_indexes(self, minimum, maximum):
        indexes = [0]
        for i, c_i in enumerate(self._centre):
            bit = 1 << i
            if maximum[i] < c_i:
                continue
            if minimum[i] >= c_i:
                indexes = [index | bit for index in indexes]
            else:
                indexes = indexes + [index | bit for index in indexes]
        return indexes

    def _object_bounds(self, obj):
        pts = obj.points()
        tol = self._tolerance
        minimum = [min(c) - tol for c in zip(*pts)]
        maximum = [max(c) + tol for c in zip(*pts)]
        return minimum, maximum

    def insert_object(self, obj):
        """
        Insert an object into the octree.

        :param obj: Object following the VolumeOctreeObject interface.
        """
        minimum, maximum = self._object_bounds(obj)
        self._insert((minimum, maximum, obj))

    def _insert(self, entry):
        if self._children is not None:
            for index in self._overlapping_child_indexes(entry[0], entry[1]):
                self._children[index]._insert(entry)
            return

        self._objects.append(entry)
        if self._can_split and len(self._objects) > self._max_objects and self._depth < self._max_depth:
            self._split()

    def _split(self):
        children = [VolumeOctree(self._sub_bounding_box(index), self._tolerance, depth=self._depth + 1,
                                 max_depth=self._max_depth, max_objects=self._max_objects)
                    for index in range(1 << len(self._centre))]
        references = 0
        for entry in self._objects:
            for index in self._overlapping_child_indexes(entry[0], entry[1]):
                children[index]._objects.append(entry)
                references += 1

        # Once a cell is only a few times the tolerance across, the expanded objects span several
        # children and subdividing only multiplies references, so keep it as a leaf.
        cell_size = max(maximum - minimum for minimum, maximum in zip(*self._bounding_box))
        if cell_size < 8.0 * self._tolerance or references > 8 * len(self._objects):
            self._can_split = False
            return

        self._children = children
        self._objects = []
        for child in children:
            if len(child._objects) > child._max_objects and child._depth < child._max_depth:
                child._split()

    def _candidates(self, x):
        """
        Generator of objects whose expanded bounding box contains x.
        """
        node = self
        while node._children is not None:
            node = node._children[node._child_index_lookup(x)]

        for minimum, maximum, obj in node._objects:
            if all(minimum[i] <= x[i] <= maximum[i] for i in range(len(x))):
                yield obj

    def _candidates_with_lower_bounds(self, x):
        """
        Get (lower bound distance, object) for objects whose expanded bounding box contains x,
        nearest lower bound first. The lower bound is the distance from x to the object's
        bounding box.
        """
        node = self
        while node._children is not None:
            node = node._children[node._child_index_lookup(x)]

        tol = self._tolerance
        candidates = []
        for minimum, maximum, obj in node._objects:
            if all(minimum[i] <= x[i] <= maximum[i] for i in range(len(x))):
                sq_distance = 0.0
                for i in range(len(x)):
                    excess = max(minimum[i] + tol - x[i], x[i] - maximum[i] + tol, 0.0)
                    sq_distance += excess * excess
                candidates.append((math.sqrt(sq_distance), len(candidates), obj))

        candidates.sort()
        return [(lower_bound, obj) for lower_bound, _, obj in candidates]

    def find_object(self, x):
        """
        Find the nearest object within tolerance of x.

        :param x: Coordinates in a list.
        :return: Nearest object or None.
        """
        nearest_distance = math.inf
        nearest_object = None
        for lower_bound, obj in self._candidates_with_lower_bounds(x):
            if lower_bound >= nearest_distance:
                # No remaining object can be nearer.
                break
            d = obj.distance(x, self._tolerance)
            if d < self._tolerance and d < nearest_distance:
                nearest_distance = d
                nearest_object = obj

        return nearest_object

    def find_objects(self, x):
        """
        Find all objects within tolerance of x, nearest first.

        :param x: Coordinates in a list.
        :return: List of objects.
        """
        found = []
        for obj in self._candidates(x):
            d = obj.distance(x, self._tolerance)
            if d < self._tolerance:
                found.append((d, len(found), obj))

        return [obj for _, _, obj in sorted(found)]

    def __repr__(self):
        indent = '  ' * self._depth
        if self._children is None:
            return f'{indent}leaf {self._centre} [{len(self._objects)}]\n'

        return f'{indent}{self._centre} - \n' + ''.join([f'{child}' for child in self._children])


def define_bounding_box():
    """
    From an initial point define a bounding box that covers everything.
    Return the top, back, left and bottom, front, right points to define
    the box.

    :return: A list of two 3D points defining the extent of the bounding box.
    """
    return [[math.inf, math.inf, math.inf], [-math.inf, -math.inf, -math.inf]]
