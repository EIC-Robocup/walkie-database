"""Merge detections into objects, in the style of ConceptGraphs. No ROS and no SQL.

The node hands this module detections that are already in the map frame
(:class:`MapDetection`). Each one either joins the object it matches best, or
starts a new one. An object is a :class:`Track`: its merged cloud, its label
counts, a weighted mean of its embeddings, and its counters.

Matching (``ObjectMemory.add``)
    A detection whose label is in ``ignore_labels`` (walls, floors and other parts
    of the building) is dropped. Any other detection matches a track by a spatial
    similarity plus a visual one, each from 0 to 1, whose sum must reach
    ``match_threshold``. The spatial similarity is the share of the detection's
    points that lie within ``match_distance`` of the track's points. When the track
    answers to the detection's label, it is at least the share of the smaller of the
    two boxes that the boxes have in common, so that a partial view of a large piece
    of furniture still matches; but not for a movable track (unless ``recent_views``
    is 0), whose cloud can hold two places with empty space between them. The visual
    similarity is the cosine of the two embeddings, clipped at 0. Without both
    embeddings it is 1 when the track answers to the label, and otherwise
    ``other_label_similarity`` for a movable track and 0 for an anchor. A movable
    track answers to every label it was ever given; an anchor only to its main label.
    A detection never joins a track of the other layer: furniture labels make
    anchors, and every other label makes movable objects. On an equal sum a seeded
    track wins, then a stored one.

Upkeep (``ObjectMemory.maintain``)
    Every few seconds: each changed track keeps its largest DBSCAN cluster and
    gets a new upright box, and an anchor gets the height of its top surface
    (:func:`surface_height`). An anchor's box holds its whole cloud. A movable
    track's box holds only its newest spot: of its ``recent_views`` newest
    detections, those from the newest camera viewpoint that agree on where it is
    (``viewpoint_distance``, ``spot_distance``, ``spot_views``). Its cloud always
    holds that spot. Once one viewpoint has seen the object leave one place for
    another within one stay (``move_gap_s``), the track keeps where and when it
    arrived, and its recent detections are only those since. Once that viewpoint
    has also seen it at the spot it arrived at ``settle_s`` after it arrived, its
    cloud is only those detections that lie at the spot, and the place it left is
    forgotten. Until then that place still matches, so an object put straight back
    stays one track. Views from different viewpoints never start or settle a
    forgetting, since their localizations can differ by more than a move, but a
    settle drops their detections since the arrival that lie apart from the spot.
    An unconfirmed track that has not been seen for
    ``ghost_age_s`` is dropped; and two tracks that overlap and look alike merge,
    after which the merged track is cleaned and measured again in the same round.
    A track is confirmed once it has been seen in ``confirm_views`` arrays, each
    array counted once even when two merged tracks both saw it (for stored
    objects, the save counts the arrays against the store). Only a
    confirmed track gets an object id and a row in the store, so a one-off false
    detection never reaches it. An anchor track the memory made is not confirmed
    before ``confirm_views`` of its detections had enough points above the floor to
    measure (``slab_min_points``, ``slab_floor_clearance``, ``slab_cluster_share``,
    ``slab_cluster_gap``), nor while most of those were thin slabs
    (``slab_thickness``), however often it is seen: it is a wall or a door the
    detector named as furniture.

A seeded anchor is a fixed track: it has a box and no points. A detection of its
label that falls in its box confirms it, and changes no geometry. An anchor track
that lies mostly inside its box is merged into it at upkeep, whatever its label,
and the seeded anchor keeps its own.

States (``Track.state``)
    A track is present, held or missing. SetObjectState makes a stored track held
    when the robot grasps it, and takes it out of the hand again
    (:meth:`ObjectMemory.apply_state`). A held track keeps its cloud and merges with
    nothing. It takes the movable detections that lie near its gripper
    (``hand_absorb_radius_m``) and no others, and they change none of its geometry
    or names, so the object in the hand never starts a second track, stretches its
    box or takes the name the detector gives it half hidden by the fingers. Once
    it leaves the hand it is missing, without its cloud
    and box, and the object's next detections start a new track where it is now;
    handed over, it leaves the memory. A held track with no news for
    ``held_timeout_s`` turns missing. On an equal match a present track takes the
    detection before a missing one. In a merge a stored track keeps its id, and
    of two stored tracks a present one does. A missing track that takes in a
    present one counts the arrays that showed it toward ``revive_views``.

Missing from view (``ObjectMemory.add`` with a :class:`CameraView`)
    An array also tells where the camera looked. A confirmed present movable track
    with a box that none of the array's detections joined counts a clear view when
    the camera stood still since the array before (``max_camera_speed_mps``,
    ``max_camera_turn_radps``; the detector misses most objects in an image taken
    on the move) and stands near the camera of one of the track's recent detections
    (``seen_from_radius_m``), no detection of a label it answers to lies within
    ``match_distance`` of its box, the detector was asked for its label, its box
    centre lies between ``min_clear_range_m`` and ``max_clear_range_m`` in front of
    the camera and projects at least ``frustum_margin_px`` inside the image, and
    nothing hides it: no detection whose 2D box covers that pixel and whose nearest
    point is nearer, no other present track whose projected box covers it and whose
    centre is nearer, and no gripper that projects within ``hand_occlusion_px`` of
    it and is not well behind it. After ``missing_views`` clear views over at least
    ``missing_min_s`` it turns missing and keeps its cloud and box, so it still
    matches. A detection that joins it starts the count again, and
    ``revive_views`` arrays that show a missing track make it present again.

See docs/architecture/object-memory.md, ADR-0025 (matching without embeddings),
ADR-0026 (top surfaces and ``on`` relations) and ADR-0032 (a movable object's box
from its newest spot).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from walkie_database.geometry import quaternion_of_yaw

ANCHOR, MOVABLE = "anchor", "movable"
DEFAULT_ANCHOR_LABELS = ("chair", "table", "shelf", "cabinet", "sofa")
# Parts of the building, not objects. A detector that is asked for them names walls
# as walls instead of as the nearest furniture, and the memory drops them.
DEFAULT_IGNORED_LABELS = ("wall", "floor", "ceiling", "door", "window")
# The states a track can be in, as object.state names them. The store has more, but
# the memory holds only these three and drops a track that was handed over.
PRESENT, HELD, MISSING, HANDED_OVER = "present", "held", "missing", "handed_over"
# p_exist of an object that is where the store has it, and of one that is not.
PRESENT_P_EXIST = 0.9
MISSING_P_EXIST = 0.1
# Metres. A detection or a present track hides a track's box centre from the camera
# when it is this much nearer. A gripper hides it unless it is this much farther.
NEARER_BY_M = 0.05
HAND_BEHIND_BY_M = 0.15
# Seconds. The camera's motion at an array is measured from the array before, when
# that one is at most this much older. An array without one counts no clear view.
MOTION_WINDOW_S = 1.0
# Metres. A point this close to the camera's image plane, or behind it, has no pixel.
_MIN_DEPTH = 1e-6


def p_exist_for(state: str, p_exist: float) -> float:
    """The p_exist an object with *p_exist* gets in a new state.

    Held, it surely exists. Missing, the store no longer knows where it is. Handed
    over, it keeps its own.
    """
    if state in (PRESENT, HELD):
        return max(p_exist, PRESENT_P_EXIST)
    if state == MISSING:
        return MISSING_P_EXIST
    return p_exist


@dataclass(frozen=True)
class StateChange:
    """A state change the memory made itself, for the next save to record as an object_event."""

    old_state: str
    new_state: str
    stamp: float
    cause: str


@dataclass(frozen=True)
class MergeConfig:
    voxel_size: float = 0.025  # metres, the grid every cloud is downsampled to
    # A point this close to a track's point overlaps it. It covers the error between
    # two visits: in the Chula drive, views of one object landed 0.10-0.20 m apart,
    # while AMCL's correction of the odometry, measured at the robot, peaked near 0.5 m.
    match_distance: float = 0.10
    match_threshold: float = 1.1  # spatial plus visual similarity needed to join
    min_spatial: float = 0.1  # below this a detection never joins, however alike
    max_points: int = 20000  # per track, after downsampling
    confirm_views: int = 3  # arrays that must show a track before it is stored
    ghost_age_s: float = 15.0  # an unconfirmed track unseen this long is dropped
    dbscan_eps: float = 0.08  # metres
    dbscan_min_points: int = 8
    duplicate_spatial: float = 0.5  # two tracks this entangled may be one object
    duplicate_visual: float = 0.8  # and look at least this alike (cosine)
    box_percentile: float = 2.0  # the box ignores this share of points on each side
    # Without both embeddings, the visual similarity of a movable track and a label it
    # never had. The same label counts 1. Above 0, a well-overlapping detection can
    # join under another name, which the detector gives a small object from some
    # views. Anchors always need a shared label: furniture stands within
    # match_distance of other furniture (stools at a table), so overlap alone would
    # join them.
    other_label_similarity: float = 0.5
    # The share of an anchor track's points inside a seeded anchor's box (grown by
    # match_distance) that makes it the seeded anchor, whatever its name. Furniture
    # does not share its space, so the detector has named part of the seeded anchor
    # otherwise: a strip of a sofa a table, the top of a table a chair.
    seed_containment: float = 0.8
    # A detection of an anchor is thin when its points, across their main horizontal
    # direction (box_percentile on each side), span less than this. An anchor track
    # the memory made is never confirmed while more than half of its detections are
    # thin: it is a wall, a partition or an open door that the detector named as
    # furniture. Each detection is one camera pose, so localization drift between
    # views cannot thicken it, as it does the merged cloud. In the simulated Chula
    # drive, the median detection of a wall or a door spanned at most 0.027 m, and of
    # furniture at least 0.10 m. 0 turns the rule off.
    slab_thickness: float = 0.05
    # A detection of an anchor is measured for slab_thickness only with at least this
    # many points after downsampling, and an anchor track the memory made is not
    # confirmed before confirm_views of its detections were measured. A sparse
    # fragment's span says nothing of its shape: in the Chula drive, seven fragments
    # of 14 to 34 points stored a partition before any view of its face, and nine in
    # ten detections of each piece of furniture had 50 points or more.
    slab_min_points: int = 50
    # Metres above the map frame's floor (z 0). A detection is measured without its
    # points below this. When one DBSCAN cluster then holds at least
    # slab_cluster_share of the rest, it is measured on that cluster and the clusters
    # within slab_cluster_gap of it. In a live Chula run, three masks of a wall's end
    # took in the seat of a stool, a cluster 0.96 to 1.04 m from the wall's with 9 to
    # 13% of the points above the floor, and two of them the floor in front of the
    # wall, which joins the wall's cluster. The wall was stored as a chair.
    slab_floor_clearance: float = 0.05
    # Below this share, the clusters are measured together, as a stool's legs. On the
    # Chula recordings, no detection of furniture changed its verdict at 0.8 from
    # measuring all its points; at 0.75 one of the shelf's turned thin, and at 0.9 two
    # of the three masks of the wall's end stayed thick.
    slab_cluster_share: float = 0.8
    # Metres. A cluster this close to the main one is part of the same thing, as a
    # chair's seat beside its back. On the Chula recordings any value from 0.15 to 0.7
    # gave the same verdicts.
    slab_cluster_gap: float = 0.5
    # A movable object's box is measured on its newest spot, not on its whole cloud. A
    # bottle that a person moves stays one track, and a box of all its views covers
    # every place it stood: on the robot, a bottle moved twice in front of a still
    # camera kept a box of 0.38 by 0.27 m, too wide to grasp, with its centre 0.077 m
    # from the bottle. The newest viewpoint also holds the localization the robot
    # uses now, so a grasp aims in the frame it moves in. A movable track keeps this
    # many of its newest detections for its box, and forgets the place it left once
    # one viewpoint has seen it move and it has stayed at the new place, seen by the
    # same viewpoint (settle_s).
    # 0 measures the box on the whole cloud, as anchors are, keeps every place in
    # the cloud, and matches by the box around them, as before ADR-0032.
    recent_views: int = 10
    # Metres. Detections whose cameras stand this close come from one viewpoint.
    viewpoint_distance: float = 0.05
    # Metres. Detections from one viewpoint whose centres lie this close show the
    # object at one spot. On the robot, with the camera still, a still object's centre
    # lay within 0.006 m of the median of the five detections before it in nine
    # detections of ten, and within 0.023 m in 99 of 100.
    spot_distance: float = 0.04
    # The box holds the newest spot that this many detections from the viewpoint agree
    # on, so one stray mask does not move it, and an object that moves takes this many
    # detections, about 1.4 s on the robot, to move it. Without such a spot, it holds
    # the largest group, the newest on a tie: a new viewpoint moves it at once. The
    # object was seen to move when this many of the viewpoint's other detections also
    # agree, on another place, before the spot and apart from it.
    spot_views: int = 3
    # Seconds. A move is seen only within one stay at a viewpoint: the spot's oldest
    # detection comes at most this long after the newest one of the place it left.
    # Detections came about 0.46 s apart on the robot. A robot that comes back to the
    # same pose on a later visit carries another localization, which can put a still
    # object a spot away from where the last visit saw it. Finite and at least 0; 0
    # never sees a move, so the cloud keeps every place the object stood while its
    # box still follows it.
    move_gap_s: float = 10.0
    # Seconds. After a move, the cloud keeps the place the object left until the
    # viewpoint that saw the move has seen the object at the spot it came to this
    # long after it came there. A bottle that a person lifts to look at and puts
    # straight back, or that the hand lifts and sets down again, still matches its
    # place and stays one track. Finite and at least 0; 0 forgets the place at the
    # upkeep that sees the move.
    settle_s: float = 5.0
    # A present movable track turns missing once this many arrays had a clear view of
    # its box and none of their detections joined it, the last at least missing_min_s
    # seconds after the first. A view that is not clear counts nothing, and a detection
    # that joins the track starts the count again. A missing track that kept its cloud
    # turns present again once detections of revive_views arrays joined it.
    missing_views: int = 5
    missing_min_s: float = 2.0
    revive_views: int = 2
    # Metres from the camera. Only a box centre in this range counts as in clear view:
    # beyond it the detector and the depth miss small objects.
    min_clear_range_m: float = 0.40
    max_clear_range_m: float = 2.20
    # Pixels. A box centre that projects this close to the image border is not in clear view.
    frustum_margin_px: int = 40
    # Pixels. A box centre this close to the projection of a gripper in front of it is
    # hidden by the robot's own arm.
    hand_occlusion_px: int = 80
    # Metres and radians per second. A view is clear only when the camera moved and
    # turned no faster than this since the array before (MOTION_WINDOW_S). On
    # chula-drive-01 the detector found 99% of the objects in view while the camera
    # stood still, about half while it moved 0.02 to 0.2 m/s, and none faster.
    max_camera_speed_mps: float = 0.02
    max_camera_turn_radps: float = 0.05
    # Metres. A view of a track is clear only from a camera this close to the camera
    # of one of its recent detections (recent_views); any camera, when none of them
    # has one. The detector finds an object from some places and not from others:
    # on chula-drive-01 it never found a flat plate from 1.8 m away, nor a chips bag,
    # which it named a cup or a bottle, from 0.5 m beside where it had.
    seen_from_radius_m: float = 0.3
    # Metres. A held track takes a movable detection whose centre lies this close to
    # its gripper, and the detection changes no geometry: the object moves with the hand.
    # It covers half a bottle's height (0.11 m), the hand's offset from the grasp
    # (0.08 m) and the depth's noise.
    hand_absorb_radius_m: float = 0.22
    # Seconds. A held track that has had no state change and no detection near its
    # gripper for this long turns missing (cause held_timeout). 0 never times out.
    # The head camera rarely sees the hand during a carry, so it must outlast a task:
    # a hold that ends early makes the agent refuse to place what it still holds. It
    # only clears a hold that no one ended, such as one left from the day before.
    held_timeout_s: float = 3600.0
    surface_bin: float = 0.02  # metres, the height bins that find an anchor's top surface
    surface_min_share: float = 0.3  # of the fullest bin's points, for a bin to be a surface
    anchor_labels: tuple[str, ...] = DEFAULT_ANCHOR_LABELS
    ignore_labels: tuple[str, ...] = DEFAULT_IGNORED_LABELS

    def __post_init__(self) -> None:
        # The replay and tests set them without the node's checks. Out of range,
        # they would change a rule without a word: a negative or NaN move_gap_s sees no
        # move, a NaN settle_s never forgets the place left, a NaN held_timeout_s
        # never times out, and a NaN camera limit never counts a clear view.
        for name in ("move_gap_s", "settle_s", "missing_min_s", "held_timeout_s",
                     "max_camera_speed_mps", "max_camera_turn_radps", "seen_from_radius_m"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and at least 0, not {value}.")

    def layer_of(self, label: str) -> str:
        return ANCHOR if label in self.anchor_labels else MOVABLE


@dataclass(frozen=True)
class Box:
    """An upright box in the map: a centre, full side lengths and a yaw."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float = 0.0

    @property
    def rotation(self) -> tuple[float, float, float, float]:
        return quaternion_of_yaw(self.yaw)

    @property
    def bottom(self) -> float:
        return self.center[2] - self.size[2] / 2

    @property
    def top(self) -> float:
        return self.center[2] + self.size[2] / 2

    def footprint(self) -> list[tuple[float, float]]:
        """The four corners of the box seen from above, counter-clockwise."""
        cx, cy, _ = self.center
        hx, hy = self.size[0] / 2, self.size[1] / 2
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return [
            (cx + c * x - s * y, cy + s * x + c * y)
            for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        ]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The axis-aligned bounds of the box, as two arrays of x, y, z."""
        corners = np.array(self.footprint())
        low = np.array([*corners.min(axis=0), self.bottom])
        high = np.array([*corners.max(axis=0), self.top])
        return low, high

    def contains(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Which of N points lie in the box grown by *margin* on every side."""
        local = points - np.asarray(self.center)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x = c * local[:, 0] + s * local[:, 1]
        y = -s * local[:, 0] + c * local[:, 1]
        half = np.asarray(self.size) / 2 + margin
        return (np.abs(x) <= half[0]) & (np.abs(y) <= half[1]) & (np.abs(local[:, 2]) <= half[2])


@dataclass(frozen=True)
class Sighting:
    """What the store keeps of one detection that joined a track (object_observation)."""

    stamp: float
    label: str
    score: float
    n_points: int
    center: tuple[float, float, float]
    view_quality: float
    camera_position: tuple[float, float, float] | None = None
    camera_rotation: tuple[float, float, float, float] | None = None
    color_shares: tuple[float, ...] | None = None


@dataclass(frozen=True, eq=False)
class View:
    """One of a movable track's newest detections, kept to measure its box. In memory only."""

    stamp: float
    center: np.ndarray  # the mean of its downsampled points
    camera: np.ndarray | None  # the camera's position in the map, when known
    points: np.ndarray  # downsampled


@dataclass(frozen=True, eq=False)
class Arrival:
    """Where and when one viewpoint saw a movable object come to its newest spot. In memory only."""

    stamp: float  # the first detection at the spot
    camera: np.ndarray | None  # the viewpoint that saw the move, None when no view had a camera
    views: tuple[View, ...]  # the spot's views then, to tell whether a later spot is the same place


@dataclass
class MapDetection:
    """One detection, with its points already in the map frame."""

    label: str
    score: float
    points: np.ndarray  # N rows of x, y, z, float64
    stamp: float
    view_quality: float = 0.0
    model: str = ""  # empty when there is no embedding
    embedding: np.ndarray | None = None  # unit length
    camera_position: tuple[float, float, float] | None = None
    camera_rotation: tuple[float, float, float, float] | None = None
    color_shares: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ImageBox:
    """One detection of an array in its image: its 2D box in pixels, and how far its nearest point is.

    *min_z* is the camera-frame depth of the detection's nearest point, 0 when it has
    no points, so that a detection whose depth is unknown hides what it covers.
    """

    u_min: float
    v_min: float
    u_max: float
    v_max: float
    min_z: float

    def covers(self, u: float, v: float) -> bool:
        return self.u_min <= u <= self.u_max and self.v_min <= v <= self.v_max


@dataclass(frozen=True)
class CameraView:
    """Where the camera looked when it took one array, and what the detector looked for.

    *position* and *rotation* (x, y, z, w) are the camera's optical frame in the map:
    x right, y down, z forward. The image size and pinhole intrinsics come from the
    array's camera_info, *classes* are the labels the detector was asked for, and
    *detections* holds every detection of the array, with or without points.
    """

    stamp: float
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    classes: frozenset[str]
    detections: tuple[ImageBox, ...] = ()

    def to_camera(self, points) -> np.ndarray:
        """Points in the map, as N rows of x, y, z in the camera's optical frame."""
        offset = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(self.position, dtype=np.float64)
        return offset @ rotation_matrix(self.rotation)

    def pixels(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where points in the optical frame, in front of the camera, land in the image: u and v."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return self.fx * points[:, 0] / points[:, 2] + self.cx, self.fy * points[:, 1] / points[:, 2] + self.cy


@dataclass
class Track:
    """One object being merged. *object_id* is None until the store holds it."""

    key: int  # in memory only, never shown
    layer: str
    points: np.ndarray
    labels: dict[str, int]
    first_seen: float
    last_seen: float
    n_detections: int = 0
    # Arrays that showed it; an array with two of its detections counts once. Exact
    # for a track the store has not seen. For a stored track, a merge with another
    # stored one can count an array both saw twice until the next save, which counts
    # it again against the stored observations.
    n_views: int = 0
    best_view_quality: float = 0.0
    model: str = ""
    embedding_sum: np.ndarray | None = None
    object_id: int | None = None
    fixed: bool = False  # a seeded anchor, whose box never changes
    box: Box | None = None
    surface_z: float | None = None  # an anchor's top surface, below the things on it
    dirty: bool = True  # changed since the store last saw it
    needs_cleanup: bool = True  # changed since its last denoise and box
    sightings: list[Sighting] = field(default_factory=list)  # not yet in the store
    # The stamps of the arrays counted in n_views that the store does not hold yet.
    # A save empties it with the sightings, so it stays as small as they are.
    unsaved_views: set[float] = field(default_factory=set)
    # False until a save has counted the views against the store, and again after the
    # track absorbs a stored object, whose history the store must count with its own.
    views_counted: bool = False
    # An anchor's detections measured for MergeConfig.slab_thickness, and how many of
    # them were thinner. In memory only: a stored track is never held back.
    measured_detections: int = 0
    thin_detections: int = 0
    # A movable track's newest detections (MergeConfig.recent_views), oldest first. In
    # memory only: a track loaded from the store keeps its stored box until it is seen.
    recent: list[View] = field(default_factory=list)
    # Where and when one viewpoint saw a movable track move to its newest spot, until
    # that viewpoint has seen it stand there settle_s and its cloud forgets the place
    # it left, or has seen it at another place without a move. None while no move
    # waits. In memory only, as recent is: a restart drops a waiting move.
    arrival: Arrival | None = None
    # PRESENT, HELD or MISSING, and the store's p_exist for it. A held track has the
    # gripper frame that holds it and the time it was taken.
    state: str = PRESENT
    p_exist: float = PRESENT_P_EXIST
    gripper_frame: str | None = None
    held_since: float | None = None
    # Clear views that showed nothing of a present track since a detection last joined
    # it, and the stamp of the first; and the stamps of the arrays whose detections
    # joined a missing track. In memory only, as recent is.
    miss_views: int = 0
    first_miss_stamp: float | None = None
    revive_stamps: set[float] = field(default_factory=set)
    # State changes the memory made itself, which the next save records.
    state_changes: list[StateChange] = field(default_factory=list)
    _tree: cKDTree | None = None
    _bounds: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def label(self) -> str:
        """The label given most often. A tie goes to the first name in order."""
        return min(self.labels, key=lambda name: (-self.labels[name], name))

    @property
    def embedding(self) -> np.ndarray | None:
        if self.embedding_sum is None:
            return None
        norm = float(np.linalg.norm(self.embedding_sum))
        return None if norm == 0.0 else self.embedding_sum / norm

    @property
    def matchable(self) -> bool:
        """Whether detections and other tracks may join it: present or missing, with geometry to match."""
        return self.state in (PRESENT, MISSING) and (self.box is not None if self.fixed else len(self.points) > 0)

    def confirmed(self, config: MergeConfig) -> bool:
        if self.fixed or self.object_id is not None:
            return True
        return self.n_views >= config.confirm_views and not self.held_back(config)

    def held_back(self, config: MergeConfig) -> bool:
        """Whether the track is an anchor the memory made that its detections have not shown to be furniture.

        That is, fewer than ``confirm_views`` of them were measured, or more than half
        of those were thin slabs (``MergeConfig.slab_thickness``). A seeded or stored
        track never is.
        """
        if self.layer != ANCHOR or self.fixed or self.object_id is not None or config.slab_thickness <= 0:
            return False
        return self.measured_detections < config.confirm_views or 2 * self.thin_detections > self.measured_detections

    def tree(self) -> cKDTree | None:
        if self._tree is None and len(self.points):
            self._tree = cKDTree(self.points)
        return self._tree

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self._bounds is None:
            if self.fixed and self.box is not None:
                self._bounds = self.box.bounds()
            else:
                self._bounds = (self.points.min(axis=0), self.points.max(axis=0))
        return self._bounds

    def set_points(self, points: np.ndarray) -> None:
        self.points = points
        self._tree = None
        self._bounds = None

    def saved(self, n_views: int) -> None:
        """The store now holds the track, with *n_views* counted against its observations."""
        self.n_views = n_views
        self.dirty = False
        self.sightings.clear()
        self.unsaved_views.clear()
        self.state_changes.clear()
        self.views_counted = True


@dataclass
class Maintenance:
    """What one round of upkeep changed in the stored objects."""

    merged: list[tuple[int, int]] = field(default_factory=list)  # (loser id, winner id)
    dropped: int = 0  # unconfirmed tracks that never reached the store


def rotation_matrix(rotation: Sequence[float]) -> np.ndarray:
    """The 3 by 3 matrix of a unit quaternion (x, y, z, w), for many points at once."""
    x, y, z, w = rotation
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """One point per occupied voxel: the mean of the points in it."""
    if len(points) == 0:
        return points.reshape(0, 3)
    cells = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def upright_box(points: np.ndarray, *, percentile: float, minimum: float) -> Box:
    """A box whose sides follow the main horizontal direction of the points.

    The extent leaves out *percentile* per cent of the points on each side, so a few
    stray depth points do not stretch it. No side is below *minimum*.
    """
    xy = points[:, :2]
    middle = xy.mean(axis=0)
    yaw = 0.0
    if len(points) >= 3:
        covariance = np.cov((xy - middle).T)
        if np.all(np.isfinite(covariance)) and np.trace(covariance) > 1e-12:
            _, vectors = np.linalg.eigh(covariance)
            major = vectors[:, 1]
            yaw = math.atan2(major[1], major[0])
            # A box looks the same turned by half a turn, so keep the yaw in (-pi/2, pi/2].
            if yaw <= -math.pi / 2:
                yaw += math.pi
            elif yaw > math.pi / 2:
                yaw -= math.pi
    c, s = math.cos(yaw), math.sin(yaw)
    rotated = np.column_stack(
        (c * (xy[:, 0] - middle[0]) + s * (xy[:, 1] - middle[1]),
         -s * (xy[:, 0] - middle[0]) + c * (xy[:, 1] - middle[1]),
         points[:, 2])
    )
    low = np.percentile(rotated, percentile, axis=0)
    high = np.percentile(rotated, 100.0 - percentile, axis=0)
    mid = (low + high) / 2
    size = np.maximum(high - low, minimum)
    center = (middle[0] + c * mid[0] - s * mid[1], middle[1] + s * mid[0] + c * mid[1], mid[2])
    return Box(tuple(float(v) for v in center), tuple(float(v) for v in size), float(yaw))


def surface_height(points: np.ndarray, *, bin_size: float, min_share: float) -> float | None:
    """The height of the highest dense horizontal layer of points.

    A table's cloud holds the points of the things on it too, so the top of its box
    is the top of the tallest bottle. Its top is the highest height bin that holds at
    least *min_share* of the points of the fullest bin. Each bin counts with its two
    neighbours, so a plane that straddles a bin edge still counts in full.
    """
    if len(points) == 0:
        return None
    z = points[:, 2]
    bins = np.floor((z - z.min()) / bin_size).astype(np.int64)
    counts = np.bincount(bins)
    smooth = counts + np.r_[0, counts[:-1]] + np.r_[counts[1:], 0]
    top = int(np.flatnonzero(smooth >= min_share * smooth.max())[-1])
    window = counts[max(0, top - 1) : top + 2]
    peak = max(0, top - 1) + int(np.argmax(window))
    return float(np.median(z[bins == peak]))


def largest_cluster(
    points: np.ndarray, *, eps: float, min_points: int, holding: np.ndarray | None = None
) -> np.ndarray:
    """The points of the largest DBSCAN cluster, or all of them when there is none.

    With *holding*, also the point nearest each of those points, within *eps*, and
    every cluster such a point is in: the points a box is measured on stay in the
    cloud, also when they lie apart from its largest cluster.
    """
    if len(points) < min_points:
        return points
    labels = DBSCAN(eps=eps, min_samples=min_points).fit(points).labels_
    kept = labels[labels >= 0]
    if len(kept) == 0:
        return points
    keep = labels == np.bincount(kept).argmax()
    if holding is not None and len(holding):
        distances, nearest = cKDTree(points).query(holding, distance_upper_bound=eps)
        nearest = nearest[np.isfinite(distances)]
        keep[nearest] = True
        keep |= np.isin(labels, labels[nearest][labels[nearest] >= 0])
    return points[keep]


def _apart(a: Sequence[View], b: Sequence[View]) -> bool:
    """Whether the points of two groups of views fill horizontal boxes that do not overlap."""
    pa = np.vstack([view.points for view in a])[:, :2]
    pb = np.vstack([view.points for view in b])[:, :2]
    return bool(np.any(pa.min(axis=0) > pb.max(axis=0)) or np.any(pb.min(axis=0) > pa.max(axis=0)))


def _box_overlap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], pad: float) -> float:
    """The share of the smaller of two axis-aligned boxes that lies in both."""
    low = np.maximum(a[0] - pad, b[0] - pad)
    high = np.minimum(a[1] + pad, b[1] + pad)
    common = float(np.prod(np.clip(high - low, 0.0, None)))
    if common == 0.0:
        return 0.0
    volumes = [float(np.prod(box[1] - box[0] + 2 * pad)) for box in (a, b)]
    return min(1.0, common / min(volumes))


def _boxes_touch(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], pad: float) -> bool:
    return bool(np.all(a[0] - pad <= b[1]) and np.all(b[0] - pad <= a[1]))


def _is_called(track: Track, label: str) -> bool:
    """Whether a label is one of the track's names.

    A movable track answers to every label it was ever given, since the detector
    names a small object differently from some views. An anchor answers only to its
    main label: a sofa sometimes seen as a table must not pull in a table next to
    it, and a table seen once as a chair must not pull in the stools.
    """
    return label == track.label if track.layer == ANCHOR else label in track.labels


def _in_front(corners: np.ndarray) -> np.ndarray:
    """The points whose hull is the part of a box, given by its corners in an optical frame, in front of the camera.

    These are the corners in front, and where each segment between a corner in front
    and one behind crosses the plane _MIN_DEPTH ahead. Every such point lies in the
    box, so the hull is the part in front exactly. No points when none is in front.
    """
    depths = corners[:, 2]
    ahead = depths > _MIN_DEPTH
    if ahead.all() or not ahead.any():
        return corners[ahead]
    first, second = np.triu_indices(len(corners), 1)
    crossing = ahead[first] != ahead[second]
    a, b = corners[first[crossing]], corners[second[crossing]]
    share = (_MIN_DEPTH - a[:, 2]) / (b[:, 2] - a[:, 2])
    return np.vstack((corners[ahead], a + share[:, None] * (b - a)))


class ObjectMemory:
    """The tracks of one map, and the rules that merge detections into them."""

    def __init__(self, config: MergeConfig | None = None, tracks: Iterable[Track] = ()) -> None:
        self.config = config or MergeConfig()
        self.tracks: list[Track] = list(tracks)
        self._next_key = max((t.key for t in self.tracks), default=0) + 1
        self._last_view: CameraView | None = None  # the newest view, to measure the camera's motion

    # Matching ----------------------------------------------------------------

    def add(
        self,
        detections: Sequence[MapDetection],
        *,
        view: CameraView | None = None,
        hand_positions: Mapping[str, Sequence[float]] | None = None,
    ) -> list[Track]:
        """Merge each detection into its best match or a new track, in order.

        Returns the track each kept detection went to. *hand_positions* maps gripper frames to their positions in the map at the
        detections' stamp, for the frames whose transform was known then. A held
        track whose gripper is among them takes the detections of the object in the
        hand first (:meth:`_holder`). Without it no detection is taken in a hand.
        *view*, where the camera looked when it took the array, counts a clear view
        of each present track the array should have shown and did not
        (:meth:`_observe_view`); an array with no detections still has one. Without
        it no track turns missing from view.
        """
        hands = self._hands(hand_positions)
        joined = []
        shown = []  # each kept detection's label and centre
        for detection in detections:
            if detection.label in self.config.ignore_labels:
                continue
            points = voxel_downsample(np.asarray(detection.points, dtype=np.float64), self.config.voxel_size)
            if len(points) == 0:
                continue
            shown.append((detection.label, points.mean(axis=0)))
            holder = self._holder(detection, points, hands)
            if holder is not None:
                self._count_in_hand(holder, detection)
                joined.append(holder)
                continue
            track = self._best_match(detection, points)
            if track is None:
                track = self._new_track(detection, points)
            else:
                self._merge_detection(track, detection, points)
                self._seen(track, detection.stamp)
            joined.append(track)
        if view is not None:
            grippers = list((hand_positions or {}).values())
            self._observe_view(view, {track.key for track in joined}, shown, grippers)
        return joined

    def _hands(self, hand_positions: Mapping[str, Sequence[float]] | None) -> list[tuple[Track, np.ndarray]]:
        """Each held movable track whose gripper's position is known, with that position."""
        if not hand_positions:
            return []
        return [
            (track, np.asarray(hand_positions[track.gripper_frame], dtype=np.float64))
            for track in self.tracks
            if track.state == HELD and track.layer == MOVABLE and track.gripper_frame in hand_positions
        ]

    def _holder(
        self, detection: MapDetection, points: np.ndarray, hands: list[tuple[Track, np.ndarray]]
    ) -> Track | None:
        """The held track whose object in the hand a detection shows, or None.

        The detection is movable, and its centre lies within ``hand_absorb_radius_m``
        of the track's gripper. The track answers to its label or looks like it (a
        visual similarity above 0, as for matching). And the centre lies no nearer
        to the centre of a confirmed present movable track than to the gripper: a
        separate object that the hand passes keeps its detections. An unconfirmed
        track there may be the object in the hand itself, seen once before TF
        reached the gripper. The nearest such gripper takes it.
        """
        if not hands or self.config.layer_of(detection.label) != MOVABLE:
            return None
        center = points.mean(axis=0)
        near = []
        for track, hand in hands:
            distance = float(np.linalg.norm(center - hand))
            if distance <= self.config.hand_absorb_radius_m and (
                _is_called(track, detection.label)
                or self._visual(track, detection.label, detection.model, detection.embedding) > 0
            ):
                near.append((distance, track))
        if not near:
            return None
        distance, holder = min(near, key=lambda item: item[0])
        for track in self.tracks:
            if (
                track.state == PRESENT
                and track.layer == MOVABLE
                and track.matchable
                and track.confirmed(self.config)
            ):
                middle = track.box.center if track.box is not None else track.points.mean(axis=0)
                if float(np.linalg.norm(center - np.asarray(middle))) < distance:
                    return None
        return holder

    @staticmethod
    def _count_in_hand(track: Track, detection: MapDetection) -> None:
        """Count a detection of the object in the hand, without its points or its name.

        The points show where the hand is. The name is often another, since the
        fingers hide part of the object, and a long carry must not rename it.
        """
        track.n_detections += 1
        track.last_seen = max(track.last_seen, detection.stamp)
        track.dirty = True

    def _best_match(self, detection: MapDetection, points: np.ndarray) -> Track | None:
        layer = self.config.layer_of(detection.label)
        bounds = (points.min(axis=0), points.max(axis=0))
        best, best_rank = None, (self.config.match_threshold, False, False, False)
        for track in self.tracks:
            if not track.matchable or track.layer != layer:
                continue
            if not _boxes_touch(track.bounds(), bounds, self.config.match_distance):
                continue
            spatial = self._spatial(track, points, bounds, same_label=_is_called(track, detection.label))
            if spatial < self.config.min_spatial:
                continue
            score = spatial + self._visual(track, detection.label, detection.model, detection.embedding)
            # On an equal score a seeded track, then a present one, then a stored one,
            # takes the detection: a stool's seat fits its seeded box and, as well, a
            # track that a mask of the wall beside it had joined to the seat.
            rank = (score, track.fixed, track.state == PRESENT, track.object_id is not None)
            if rank >= best_rank:
                best, best_rank = track, rank
        return best

    def _spatial(self, track: Track, points: np.ndarray, bounds, *, same_label: bool) -> float:
        if track.fixed:
            # A seeded anchor has a box and no points. Only its own label is checked.
            if not same_label or track.box is None:
                return 0.0
            return float(track.box.contains(points, self.config.match_distance).mean())
        distances, _ = track.tree().query(points, distance_upper_bound=self.config.match_distance)
        overlap = float(np.isfinite(distances).mean())
        if same_label and not self._follows_spot(track):
            # The cloud of an object that moves can hold two places, and a box around
            # both would take in the empty space between them. It matches by its points.
            overlap = max(overlap, _box_overlap(track.bounds(), bounds, self.config.voxel_size / 2))
        return overlap

    def _follows_spot(self, track: Track) -> bool:
        """Whether a track is boxed on its newest spot and forgets the places it left (ADR-0032)."""
        return track.layer == MOVABLE and not track.fixed and self.config.recent_views > 0

    def _visual(self, track: Track, label: str, model: str, embedding: np.ndarray | None) -> float:
        mine = track.embedding
        if embedding is not None and mine is not None and model == track.model:
            return max(0.0, float(np.dot(mine, embedding)))
        return 1.0 if _is_called(track, label) else self._other_label(track.layer)

    def _other_label(self, layer: str) -> float:
        return self.config.other_label_similarity if layer == MOVABLE else 0.0

    def _new_track(self, detection: MapDetection, points: np.ndarray) -> Track:
        track = Track(
            key=self._next_key,
            layer=self.config.layer_of(detection.label),
            points=points,
            labels={},
            first_seen=detection.stamp,
            last_seen=detection.stamp,
        )
        self._next_key += 1
        self._merge_detection(track, detection, points, fresh=True)
        self.tracks.append(track)
        return track

    def _merge_detection(self, track: Track, detection: MapDetection, points: np.ndarray, *, fresh: bool = False) -> None:
        if not fresh and not track.fixed:
            track.set_points(self._capped(voxel_downsample(np.vstack((track.points, points)), self.config.voxel_size)))
        track.labels[detection.label] = track.labels.get(detection.label, 0) + 1
        track.n_detections += 1
        if track.layer == ANCHOR and not track.fixed:
            body = self._body(points)
            if len(body) >= self.config.slab_min_points:
                # One camera pose, so its thickness holds no drift between views.
                view = upright_box(body, percentile=self.config.box_percentile, minimum=0.0)
                track.measured_detections += 1
                track.thin_detections += int(min(view.size[:2]) < self.config.slab_thickness)
        if detection.stamp not in track.unsaved_views:
            track.unsaved_views.add(detection.stamp)
            track.n_views += 1
        track.first_seen = min(track.first_seen, detection.stamp)
        track.last_seen = max(track.last_seen, detection.stamp)
        track.best_view_quality = max(track.best_view_quality, detection.view_quality)
        if detection.embedding is not None and detection.model:
            weight = max(detection.score, 1e-3)
            if track.embedding_sum is None or track.model != detection.model:
                # One model per track. A new model starts the mean again.
                track.model = detection.model
                track.embedding_sum = weight * np.asarray(detection.embedding, dtype=np.float64)
            else:
                track.embedding_sum = track.embedding_sum + weight * np.asarray(detection.embedding, dtype=np.float64)
        mean = points.mean(axis=0)
        if self._follows_spot(track):
            camera = None if detection.camera_position is None else np.asarray(detection.camera_position, dtype=np.float64)
            track.recent = self._newest([*track.recent, View(detection.stamp, mean, camera, points)])
        center = tuple(float(v) for v in mean)
        track.sightings.append(
            Sighting(
                stamp=detection.stamp,
                label=detection.label,
                score=detection.score,
                n_points=len(detection.points),
                center=center,
                view_quality=detection.view_quality,
                camera_position=detection.camera_position,
                camera_rotation=detection.camera_rotation,
                color_shares=detection.color_shares,
            )
        )
        track.dirty = True
        track.needs_cleanup = True

    def _capped(self, points: np.ndarray) -> np.ndarray:
        """At most max_points, chosen evenly, so a huge piece of furniture stays cheap."""
        if len(points) <= self.config.max_points:
            return points
        keep = np.linspace(0, len(points) - 1, self.config.max_points).astype(np.int64)
        return points[keep]

    def _newest(self, views: Iterable[View]) -> list[View]:
        """The recent_views newest of *views*, oldest first. [] when recent_views is 0."""
        if self.config.recent_views <= 0:
            return []
        return sorted(views, key=lambda view: view.stamp)[-self.config.recent_views :]

    # Missing from view -------------------------------------------------------

    def _seen(self, track: Track, stamp: float) -> None:
        """A detection joined *track*: its clear views count from 0 again, and a missing track may be back.

        A missing track turns present once detections of revive_views arrays, told
        apart by their stamps, joined it.
        """
        track.miss_views, track.first_miss_stamp = 0, None
        if track.state != MISSING:
            return
        track.revive_stamps.add(stamp)
        if len(track.revive_stamps) >= self.config.revive_views:
            track.state = PRESENT
            track.p_exist = p_exist_for(PRESENT, track.p_exist)
            track.revive_stamps.clear()
            track.state_changes.append(StateChange(MISSING, PRESENT, stamp, "seen_again"))
            track.dirty = True

    def _observe_view(
        self,
        view: CameraView,
        joined: set[int],
        shown: Sequence[tuple[str, np.ndarray]],
        grippers: Sequence[Sequence[float]],
    ) -> None:
        """Count a clear view of each present track the array should have shown, and turn missing the long unseen.

        No track counts unless the camera stood still since the array before
        (:meth:`_still`). A track counts when it is confirmed, movable, not seeded,
        present and boxed; no detection of the array joined it (*joined* holds the
        keys of those that did) or shows it at its place (:meth:`_shown_at`; *shown*
        holds each detection's label and centre); the detector was asked for its
        label; the camera stands near where it was recently seen from
        (:meth:`_seen_from`); its box centre lies min_clear_range_m to
        max_clear_range_m in front of the camera and projects at least
        frustum_margin_px inside the image; and nothing nearer hides it
        (:meth:`_hidden`). *grippers* are the grippers' positions in the map. After
        missing_views such views, the last at least missing_min_s after the first,
        the track turns missing. It keeps its cloud and box, so it still matches.
        """
        config = self.config
        last = self._last_view
        if last is None or view.stamp > last.stamp:
            self._last_view = view
        if not self._still(last, view):
            return
        candidates = [
            track for track in self.tracks
            if track.state == PRESENT and track.layer == MOVABLE and not track.fixed and track.box is not None
            and track.key not in joined and track.label in view.classes and track.confirmed(config)
            and not self._shown_at(track, shown) and self._seen_from(track, view.position)
        ]
        if not candidates:
            return
        screens = self._screens(view)
        hands = view.to_camera(grippers) if len(grippers) else np.zeros((0, 3))
        margin = config.frustum_margin_px
        for track in candidates:
            center = view.to_camera(track.box.center)
            depth = float(center[0, 2])
            if depth <= _MIN_DEPTH or not config.min_clear_range_m <= depth <= config.max_clear_range_m:
                continue
            us, vs = view.pixels(center)
            u, v = float(us[0]), float(vs[0])
            if not (margin <= u <= view.width - margin and margin <= v <= view.height - margin):
                continue
            if self._hidden(track, view, u, v, depth, screens, hands):
                continue
            track.miss_views += 1
            if track.first_miss_stamp is None:
                track.first_miss_stamp = view.stamp
            if track.miss_views >= config.missing_views and view.stamp - track.first_miss_stamp >= config.missing_min_s:
                track.state = MISSING
                track.p_exist = p_exist_for(MISSING, track.p_exist)
                track.miss_views, track.first_miss_stamp = 0, None
                track.state_changes.append(StateChange(PRESENT, MISSING, view.stamp, "not_seen_in_view"))
                track.dirty = True

    def _still(self, last: CameraView | None, view: CameraView) -> bool:
        """Whether the camera moved and turned slowly enough from *last*, the view before, to *view*.

        The speed is at most max_camera_speed_mps and the turn rate at most
        max_camera_turn_radps, both averaged from *last*, which must be older than
        *view* by at most MOTION_WINDOW_S. Without such a view the motion is not known.
        """
        if last is None or not 0 < view.stamp - last.stamp <= MOTION_WINDOW_S:
            return False
        elapsed = view.stamp - last.stamp
        moved = math.dist(view.position, last.position)
        # Two unit quaternions that differ by an angle t lie 2 sin(t / 4) apart, or
        # that far from each other's negative. Unlike an arccos of their dot
        # product, this is exactly 0 for the same rotation.
        a, b = np.asarray(last.rotation, dtype=np.float64), np.asarray(view.rotation, dtype=np.float64)
        turned = 4 * math.asin(min(1.0, float(min(np.linalg.norm(a - b), np.linalg.norm(a + b))) / 2))
        config = self.config
        return moved <= config.max_camera_speed_mps * elapsed and turned <= config.max_camera_turn_radps * elapsed

    def _shown_at(self, track: Track, shown: Sequence[tuple[str, np.ndarray]]) -> bool:
        """Whether a detection that *track* answers to has its centre within match_distance of its box.

        Such a detection shows the object at its place, also when it joined another
        track: a duplicate of it, or a neighbour that matched it better.
        """
        return any(
            _is_called(track, label) and bool(track.box.contains(center[None, :], self.config.match_distance)[0])
            for label, center in shown
        )

    def _seen_from(self, track: Track, camera: Sequence[float]) -> bool:
        """Whether *camera* stands within seen_from_radius_m of the camera of one of *track*'s recent detections.

        A track none of whose recent detections has a camera, as one loaded from the
        store and not seen since, is seen from anywhere.
        """
        cameras = [view.camera for view in track.recent if view.camera is not None]
        if not cameras:
            return True
        distances = np.linalg.norm(np.asarray(cameras) - np.asarray(camera, dtype=np.float64), axis=1)
        return bool(distances.min() <= self.config.seen_from_radius_m)

    def _screens(self, view: CameraView) -> list[tuple[Track, float, ImageBox]]:
        """Each present boxed track in front of the camera, with the depth of its box centre and its box's image.

        The image is the rectangle around the pixels of the part of the box in front
        of the camera (:func:`_in_front`).
        """
        screens = []
        for track in self.tracks:
            if track.state != PRESENT or track.box is None:
                continue
            box = track.box
            corners = view.to_camera([(x, y, z) for x, y in box.footprint() for z in (box.bottom, box.top)])
            front = _in_front(corners)
            if len(front) == 0:
                continue
            us, vs = view.pixels(front)
            image = ImageBox(float(us.min()), float(vs.min()), float(us.max()), float(vs.max()), float(front[:, 2].min()))
            screens.append((track, float(view.to_camera(box.center)[0, 2]), image))
        return screens

    def _hidden(
        self,
        track: Track,
        view: CameraView,
        u: float,
        v: float,
        depth: float,
        screens: list[tuple[Track, float, ImageBox]],
        hands: np.ndarray,
    ) -> bool:
        """Whether something nearer the camera hides *track*'s box centre, at pixel (u, v) and *depth* metres.

        That is a detection of the array whose 2D box covers the pixel and whose
        nearest point is NEARER_BY_M nearer; another present track whose box's image
        covers it and whose box centre is that much nearer; or a gripper less than
        HAND_BEHIND_BY_M behind it that lands within hand_occlusion_px of it. *hands*
        are the grippers in the optical frame.
        """
        front = depth - NEARER_BY_M
        if any(image.min_z < front and image.covers(u, v) for image in view.detections):
            return True
        if any(other is not track and centre < front and image.covers(u, v) for other, centre, image in screens):
            return True
        near = hands[(hands[:, 2] > _MIN_DEPTH) & (hands[:, 2] < depth + HAND_BEHIND_BY_M)]
        if len(near) == 0:
            return False
        us, vs = view.pixels(near)
        return bool(np.any(np.hypot(us - u, vs - v) <= self.config.hand_occlusion_px))

    # Upkeep ------------------------------------------------------------------

    def maintain(self, now: float) -> Maintenance:
        """Denoise and box changed tracks, drop ghosts, and merge duplicates.

        Every track leaves with its geometry measured from its current points, also a
        track that absorbed a duplicate in this round. A held track that timed out
        turns missing first (``held_timeout_s``).
        """
        result = Maintenance()
        self._time_out_held(now)
        for track in self.tracks:
            self._clean(track)
        before = len(self.tracks)
        self.tracks = [
            t for t in self.tracks
            if t.confirmed(self.config) or now - t.last_seen <= self.config.ghost_age_s
        ]
        result.dropped = before - len(self.tracks)
        self._merge_duplicates(result)
        return result

    def _time_out_held(self, now: float) -> None:
        """Turn missing each held track with no state change and no detection near its gripper for held_timeout_s.

        Without a time it was taken, as after a restart that found no event, the
        track counts from its last detection.
        """
        if self.config.held_timeout_s <= 0:
            return
        for track in self.tracks:
            if track.state != HELD:
                continue
            active = track.last_seen if track.held_since is None else max(track.held_since, track.last_seen)
            if now - active > self.config.held_timeout_s:
                self._set_state(track, MISSING, now)
                track.state_changes.append(StateChange(HELD, MISSING, now, "held_timeout"))
                track.dirty = True

    def _body(self, points: np.ndarray) -> np.ndarray:
        """The points of one detection that its thickness is measured on.

        Those at least ``slab_floor_clearance`` above the floor. When their largest
        DBSCAN cluster holds at least ``slab_cluster_share`` of them, only it and the
        clusters within ``slab_cluster_gap`` of it: a mask of a wall that takes in the
        floor in front of it, or a stool a metre away, would make the wall look deep.
        Otherwise, or with no cluster, all of them: the legs of a stool seen apart are
        all of it.
        """
        above = points[points[:, 2] >= self.config.slab_floor_clearance]
        if len(above) < self.config.dbscan_min_points:
            return above
        labels = DBSCAN(eps=self.config.dbscan_eps, min_samples=self.config.dbscan_min_points).fit(above).labels_
        if not (labels >= 0).any():
            return above
        main = np.bincount(labels[labels >= 0]).argmax()
        if (labels == main).sum() < self.config.slab_cluster_share * len(above):
            return above
        others = (labels >= 0) & (labels != main)
        kept = labels == main
        if others.any():
            distances, _ = cKDTree(above[kept]).query(above[others], distance_upper_bound=self.config.slab_cluster_gap)
            kept |= np.isin(labels, labels[others][np.isfinite(distances)])
        return above[kept]

    def _clean(self, track: Track) -> None:
        """Denoise a changed track, then measure its box and top surface again.

        A movable track with recent views is boxed on its newest spot (:meth:`_spot`),
        and any other track on its denoised cloud. Once the newest viewpoint has seen
        the object move, the track keeps where and when it came to the newest spot
        (``Track.arrival``), and its recent views are only the views since then, so a
        stray view of the place it left cannot bring that place back into its box. A
        merge can add the other track's older views again (:meth:`_absorb`), and the
        settle drops them. Its cloud keeps the place it left until the move settles:
        the spot comes from the arrival's viewpoint, reaches ``spot_views``, is not
        apart from the spot it arrived at, and its newest view comes ``settle_s``
        after the arrival. Then the cloud is only the recent views since the arrival
        that are not apart from the spot, and the place it left is forgotten, with any
        stray view of it during the wait. Views from another viewpoint since the
        arrival that its localization puts apart from the spot are dropped with them.
        An object put back before then still matches its place. Another viewpoint, or
        a lone stray view, never settles a move. The exception is an unknown viewpoint
        (no recent view has a camera position), which shares every viewpoint: any
        viewpoint settles a move seen from an unknown viewpoint, and a spot from an
        unknown viewpoint settles any move. The intake always gives a camera position,
        so only a direct caller meets it. When the arrival's viewpoint sees the object
        at another place without a move, as when it is put back after more than
        ``move_gap_s``, the move is dropped and the cloud keeps every place. A waiting
        move has no time bound: the arrival's viewpoint settles it whenever it sees the
        object at the arrival's spot, also on a later visit with another localization.
        The cloud also takes in the spot's points again, and keeps them and their
        clusters through the denoising, so the box always stands in the cloud that
        matches detections. New geometry marks the track dirty, so the next save
        writes it.
        """
        if track.needs_cleanup and not track.fixed and len(track.points):
            points, spot = track.points, None
            if self._follows_spot(track) and track.recent:
                views, moved, viewpoint = self._spot(track.recent)
                spot = largest_cluster(
                    voxel_downsample(np.vstack([view.points for view in views]), self.config.voxel_size),
                    eps=self.config.dbscan_eps, min_points=self.config.dbscan_min_points,
                )
                if moved:
                    track.arrival = Arrival(min(view.stamp for view in views), viewpoint, tuple(views))
                    track.recent = [view for view in track.recent if view.stamp >= track.arrival.stamp]
                arrival = track.arrival
                # Only the viewpoint that saw the move, and an agreed spot, say where the object is now.
                seen_there = (
                    arrival is not None and len(views) >= self.config.spot_views
                    and self._same_viewpoint(arrival.camera, viewpoint)
                )
                if seen_there and not _apart(arrival.views, views):
                    if max(view.stamp for view in views) - arrival.stamp >= self.config.settle_s:
                        track.recent = [
                            view for view in track.recent
                            if view.stamp >= arrival.stamp and not _apart([view], views)
                        ]
                        points = np.vstack([view.points for view in track.recent])
                        track.arrival = None
                elif seen_there:
                    # Elsewhere without a move: put back, or set down, later than move_gap_s.
                    track.arrival = None
                points = self._capped(voxel_downsample(np.vstack((points, spot)), self.config.voxel_size))
            kept = largest_cluster(
                points, eps=self.config.dbscan_eps, min_points=self.config.dbscan_min_points, holding=spot
            )
            track.set_points(kept)
            measured = kept if spot is None else spot
            track.box = upright_box(measured, percentile=self.config.box_percentile, minimum=self.config.voxel_size)
            if track.layer == ANCHOR:
                track.surface_z = surface_height(
                    kept, bin_size=self.config.surface_bin, min_share=self.config.surface_min_share
                )
            track.dirty = True
        track.needs_cleanup = False

    def _spot(self, recent: Sequence[View]) -> tuple[list[View], bool, np.ndarray | None]:
        """The recent views that show where a movable object stands now, whether it was seen to move there, and the viewpoint.

        Only the views from the newest viewpoint count: one localization, so their
        centres agree while the object stands still. The viewpoint is the camera of
        the newest view that has one, or None when none has. A view with no camera
        position shares any viewpoint, but views from two known viewpoints never
        count together. A view's group is the views whose centres lie within
        ``spot_distance`` of its own. The spot is the group of the newest view whose
        group reaches ``spot_views``, or else the largest group, the newest view's on
        a tie.

        The object was seen to move when the spot reaches ``spot_views`` and so does
        the group of another of these views (:meth:`_left`). Views from other
        viewpoints never count, since their localization may differ by more than a
        move.
        """
        viewpoint = next((view.camera for view in reversed(recent) if view.camera is not None), None)
        here = [view for view in recent if self._same_viewpoint(view.camera, viewpoint)]
        centers = np.array([view.center for view in here])
        near = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2) <= self.config.spot_distance
        best = max(range(len(here)), key=lambda i: (min(int(near[i].sum()), self.config.spot_views), here[i].stamp))
        spot = [view for view, close in zip(here, near[best]) if close]
        others = ~near[best]
        rest = [view for view, other in zip(here, others) if other]
        groups = [[view for view, close in zip(rest, row) if close] for row in near[np.ix_(others, others)]]
        moved = len(spot) >= self.config.spot_views and any(self._left(group, spot) for group in groups)
        return spot, moved, viewpoint

    def _same_viewpoint(self, a: np.ndarray | None, b: np.ndarray | None) -> bool:
        """Whether two cameras stand within ``viewpoint_distance``. An unknown camera shares any viewpoint."""
        return a is None or b is None or float(np.linalg.norm(a - b)) <= self.config.viewpoint_distance

    def _left(self, group: Sequence[View], spot: Sequence[View]) -> bool:
        """Whether the object left the place a group of views from the spot's viewpoint shows, for the spot.

        The group must reach ``spot_views``, as the spot does: one camera, so one
        localization, showed the object at two places. It must also end before the
        spot begins, since a group seen between the spot's views is a second object
        beside it; lie apart from the spot, since views that overlap it are drift or
        a partial view of a large object; and end at most ``move_gap_s`` before the
        spot begins, since a later visit to the same pose carries another
        localization.
        """
        if len(group) < self.config.spot_views:
            return False
        gap = min(view.stamp for view in spot) - max(view.stamp for view in group)
        return 0.0 < gap <= self.config.move_gap_s and _apart(group, spot)

    def _merge_duplicates(self, result: Maintenance) -> None:
        merged_any = True
        while merged_any:
            merged_any = False
            for i, a in enumerate(self.tracks):
                for b in self.tracks[i + 1 :]:
                    if self._are_duplicates(a, b):
                        winner, loser = self._winner(a, b)
                        if loser.object_id is not None and winner.object_id is None:
                            # A stored object is never tombstoned into a track the store
                            # does not hold: only a seeded anchor without an id outranks it.
                            continue
                        self._absorb(winner, loser)
                        # Measured before the next pair is compared, and before the save.
                        self._clean(winner)
                        if loser.object_id is not None:
                            result.merged.append((loser.object_id, winner.object_id))
                        self.tracks.remove(loser)
                        merged_any = True
                        break
                if merged_any:
                    break

    def _are_duplicates(self, a: Track, b: Track) -> bool:
        # A held object is in the hand, wherever its cloud says, and one without
        # geometry has nothing to compare.
        if not (a.matchable and b.matchable):
            return False
        if a.layer != b.layer or (a.fixed and b.fixed):
            return False
        if not _boxes_touch(a.bounds(), b.bounds(), self.config.match_distance):
            return False
        if a.layer == ANCHOR and (a.fixed or b.fixed) and self._inside_seeded(a, b):
            return True
        if a.layer == ANCHOR:
            same_label = a.label == b.label
        else:
            same_label = bool(set(a.labels) & set(b.labels))
        if a.fixed or b.fixed:
            fixed, other = (a, b) if a.fixed else (b, a)
            spatial = self._spatial(fixed, other.points, other.bounds(), same_label=same_label)
        else:
            spatial = max(
                self._spatial(a, b.points, b.bounds(), same_label=same_label),
                self._spatial(b, a.points, a.bounds(), same_label=same_label),
            )
        if spatial < self.config.duplicate_spatial:
            return False
        ea, eb = a.embedding, b.embedding
        if ea is not None and eb is not None and a.model == b.model:
            return float(np.dot(ea, eb)) >= self.config.duplicate_visual
        # Without embeddings, as a detection joins: a shared label, or enough overlap
        # to make up for another name.
        return same_label or spatial + self._other_label(a.layer) >= self.config.match_threshold

    def _inside_seeded(self, a: Track, b: Track) -> bool:
        """Whether one of two anchor tracks is seeded and holds most of the other's points.

        Only a seeded anchor's box is trusted for this. A box the memory measured
        can be wrong, as when stray points of a sofa reach over the coffee table
        in front of it.
        """
        fixed, other = (a, b) if a.fixed else (b, a)
        if fixed.box is None or len(other.points) == 0:
            return False
        share = float(fixed.box.contains(other.points, self.config.match_distance).mean())
        return share >= self.config.seed_containment

    @staticmethod
    def _winner(a: Track, b: Track) -> tuple[Track, Track]:
        """The track that keeps its id: a seeded anchor, then a stored one, then a present one, then the most seen."""
        def rank(t: Track):
            return (t.fixed, t.object_id is not None, t.state == PRESENT, t.n_detections, -(t.object_id or 0), -t.key)

        return (a, b) if rank(a) >= rank(b) else (b, a)

    def _absorb(self, winner: Track, loser: Track) -> None:
        if not winner.fixed:
            winner.set_points(self._capped(voxel_downsample(np.vstack((winner.points, loser.points)), self.config.voxel_size)))
        # A seeded anchor keeps its seeded name: a track it absorbs under another
        # name counts as more sightings of it.
        own = winner.label if winner.fixed else None
        for name, count in loser.labels.items():
            name = own or name
            winner.labels[name] = winner.labels.get(name, 0) + count
        winner.n_detections += loser.n_detections
        winner.measured_detections += loser.measured_detections
        winner.thin_detections += loser.thin_detections
        # An array that showed both tracks is one view of the merged object. Arrays
        # the store already holds are compared there, by the next save.
        winner.n_views += loser.n_views - len(winner.unsaved_views & loser.unsaved_views)
        winner.unsaved_views |= loser.unsaved_views
        if loser.object_id is not None:
            winner.views_counted = False
        if winner.state == MISSING and loser.state == PRESENT:
            # The arrays that showed the present track count toward revive_views, as
            # if their detections had joined the missing one.
            for stamp in sorted(loser.unsaved_views):
                self._seen(winner, stamp)
        winner.first_seen = min(winner.first_seen, loser.first_seen)
        winner.last_seen = max(winner.last_seen, loser.last_seen)
        winner.best_view_quality = max(winner.best_view_quality, loser.best_view_quality)
        if loser.embedding_sum is not None:
            if winner.embedding_sum is None:
                winner.model, winner.embedding_sum = loser.model, loser.embedding_sum.copy()
            elif winner.model == loser.model:
                winner.embedding_sum = winner.embedding_sum + loser.embedding_sum
        winner.sightings.extend(loser.sightings)
        if self._follows_spot(winner):
            winner.recent = self._newest([*winner.recent, *loser.recent])
            # The merged track keeps either track's waiting move, the newer when both
            # have one. When the older came from another viewpoint, that viewpoint can no
            # longer settle it, and the place it saw the object leave stays in the cloud
            # until the newer move settles (ADR-0032). The other track's views settle the
            # kept move only as the track's own would: from the arrival's viewpoint, at
            # the arrival's spot.
            arrivals = [arrival for arrival in (winner.arrival, loser.arrival) if arrival is not None]
            winner.arrival = max(arrivals, key=lambda arrival: arrival.stamp, default=None)
        winner.dirty = True
        winner.needs_cleanup = True

    # States ------------------------------------------------------------------

    def apply_state(
        self, object_id: int, state: str, now: float, *, gripper_frame: str | None = None
    ) -> Track | None:
        """Give a stored track a state that the store already holds, as SetObjectState wrote it.

        HELD keeps the track's cloud and box, but takes it out of matching and
        merging. MISSING drops its cloud and box, so that the object's next detections
        start a new track wherever it is now; unlike a track missing from view, it
        cannot be seen again. HANDED_OVER drops the track. No state
        change is queued, since the caller recorded it, and the track stays clean.
        State changes the memory queued but has not saved are dropped: they start
        from a state the store no longer holds. Returns the track, or None when the
        memory does not hold the object.
        """
        if state not in (HELD, MISSING, HANDED_OVER):
            raise ValueError(f"apply_state takes held, missing or handed_over, not {state}.")
        track = next((t for t in self.tracks if t.object_id == object_id), None)
        if track is None:
            return None
        if state == HANDED_OVER:
            self.tracks.remove(track)
        self._set_state(track, state, now, gripper_frame=gripper_frame)
        track.state_changes.clear()
        return track

    def restore(self, track: Track) -> Track:
        """Take in a track the store loaded for an object the memory does not hold, under a key of its own."""
        track.key = self._next_key
        self._next_key += 1
        self.tracks.append(track)
        return track

    def _set_state(self, track: Track, state: str, now: float, *, gripper_frame: str | None = None) -> None:
        """Move a track to HELD, or out of the hand to MISSING or HANDED_OVER, with its p_exist."""
        track.state = state
        track.p_exist = p_exist_for(state, track.p_exist)
        track.gripper_frame = gripper_frame if state == HELD else None
        track.held_since = now if state == HELD else None
        track.miss_views, track.first_miss_stamp = 0, None
        track.revive_stamps.clear()
        track.recent, track.arrival = [], None
        if state != HELD:
            # The cloud shows where the object stood before the hand took it.
            track.set_points(np.zeros((0, 3)))
            track.box = None
            track.surface_z = None
            track.needs_cleanup = False

    # Reading -----------------------------------------------------------------

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.confirmed(self.config)]
