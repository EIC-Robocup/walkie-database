# Object Memory

Perception sees the same cup many times, from different angles, each time as a
partial point cloud. Object memory merges those detections into one object with one
point cloud, one upright box, its labels and, when vision sent any, one embedding.
It finds the furniture's top surfaces, stores which objects rest on them, and shows
it all in RViz or Foxglove.

The method follows [ConceptGraphs](https://concept-graphs.github.io/) (Gu et al.,
2024): match each detection to an existing object by shape and by meaning, merge it
in, and clean the objects up from time to time.

!!! warning "Not built: MoveIt"
    The node publishes markers and a cloud, but no collision boxes for MoveIt
    ([MoveIt](#moveit)). An object that someone else takes away stays `present`
    until the robot has looked clearly at its empty place
    ([Known limits](#known-limits)).

To run it on the simulation, follow
[15. Run the Object Memory on the Simulation](../setup/15-scene-graph-demo.md).

## Summary

- **Perception sends one cloud per detection**, in the camera's optical frame, with
  the detection's label and score, and sometimes a CLIP vector
  ([ADR-0012](decisions/0012-per-detection-clouds-any-frame.md)).
- **The node merges in memory.** It keeps the live objects in RAM, saves the changed
  ones every `merge_period_s` (2 s) and on shutdown, and stores no raw detection
  ([ADR-0011](decisions/0011-merge-clouds-in-memory.md)).
- **Overlap and label decide a match** when there are no vectors, which is most of
  the time. A movable object may change its name, and furniture may not
  ([ADR-0025](decisions/0025-merge-by-overlap-and-label.md)).
- **Furniture gets a top surface**, measured from its points, and an object resting
  on it gets an `on` relation
  ([ADR-0026](decisions/0026-anchor-surfaces-and-on-relations.md)).
- **A seeded anchor owns its box.** Furniture the detector finds mostly inside it is
  that anchor under another name, and merges into it
  ([ADR-0028](decisions/0028-seeded-anchors-own-their-box.md)).
- **Furniture shaped like a wall is not stored.** An anchor the memory made whose
  detections are mostly thin slabs is a wall or a door the detector named as
  furniture ([ADR-0029](decisions/0029-walls-named-as-furniture.md)).
- **A movable object's box is where it stands now.** Its box holds only the newest
  detections from the camera's current viewpoint that agree on where it is, and its
  cloud always holds them. Once one viewpoint has seen it leave one place for
  another, and it has stood a few seconds at the new one, its cloud forgets the
  place it left. It matches by its points, never by
  the box around them. A moved bottle's box follows it, and a box from the current
  viewpoint is in the localization the robot moves in
  ([ADR-0032](decisions/0032-movable-box-from-the-newest-spot.md)).
- **A grasp or a clear view changes an object's state.** `set_object_state` makes it
  `held`, `missing` or `handed_over`, and clear views of its empty place make a
  present object `missing`
  ([Held, missing and handed over](#held-missing-and-handed-over)).
- **Confirmed present objects go out as markers and a cloud**, transient local, in
  the map frame ([ADR-0013](decisions/0013-publish-boxes-to-rviz-and-moveit.md)).
- **A recording replays offline** through the same code, to tune and score it
  ([ADR-0027](decisions/0027-replay-a-recording-offline.md)).

## The pipeline

```mermaid
flowchart TB
  subgraph each["For every array"]
    det["ObjectDetectionArray<br/>(one camera frame)"]
    check["Check it"]
    tf["Look up the camera<br/>in the map at its stamp"]
    assoc{"Each detection:<br/>matches a track?"}
    merge["Merge into it"]
    new["Start a new track"]
  end
  mem[("Tracks<br/>in RAM")]
  subgraph timer["Every merge_period_s, and on shutdown"]
    clean["Denoise, box, measure surfaces"]
    drop["Drop ghosts, merge duplicates"]
    write["Save the confirmed tracks,<br/>surfaces and on relations"]
    pub["Publish markers and cloud"]
  end

  det --> check --> tf --> assoc
  assoc -- yes --> merge --> mem
  assoc -- no --> new --> mem
  mem --> clean --> drop --> write --> pub
```

The code is in four modules, all under `src/walkie_database/`:

| Module | What it does |
| ------ | ------------ |
| `ros/vision_input.py` | Checks an array, and turns a checked array into map-frame detections. The node and the replay tool both call it |
| `object_memory/fusion.py` | Matching, merging and upkeep, with no ROS and no SQL |
| `object_memory/persistence.py` | Saves tracks, surfaces and relations, and loads them at start |
| `ros/markers.py` | The `MarkerArray` and the `PointCloud2` |

### 1. Receive detections

walkie-vision publishes all detections from one camera frame together, as one
`walkie_vision_msgs/ObjectDetectionArray`. The node subscribes to the topic named by
its `objects_topic` parameter (default `/walkie_vision/objects`; the simulation uses
`/walkie_vision/sim/objects`), best effort, volatile, depth 1. The array has the
`header` (the camera's optical frame and the capture time), the `camera_info`, the
`classes` it searched for, the `detections`, and a `stream_id`, a UUID made once per
publisher run. The fields of one detection:

| Field             | Type                          | What it is                                                         |
| ----------------- | ----------------------------- | ------------------------------------------------------------------ |
| `label`           | `string`                      | What the detector called it, for example `cup`                     |
| `score`           | `float32`                     | The detector's confidence, in [0, 1]                               |
| `track_id`        | `uint32`                      | A hint within `stream_id`. 0 means untracked. Never a memory id    |
| `bbox`            | `vision_msgs/BoundingBox2D`   | The box in full-image pixels                                       |
| `embedding_model` | `string`                      | Which model made `embedding`, for example `clip_vit_b16`. Empty when not sampled |
| `embedding`       | `float32[]`                   | The CLIP vector of the detection's image crop. Empty when not sampled |
| `points`          | `sensor_msgs/PointCloud2`     | The detection's points from the depth image, with the array's header. Empty with under 30 valid points |
| `crop`            | `sensor_msgs/CompressedImage` | The padded JPEG crop, with the array's header. Empty when not sampled |
| `view_quality`    | `float32`                     | How good this view is for choosing a best view, in [0, 1]          |
| `color_shares`    | `float32[]`                   | Twelve mask-only colour shares, or empty                           |

!!! info "The message lives in walkie-vision"
    The node receives this type and does not own it, so it stays in its
    producer's package. This repository builds `walkie_vision_msgs` from the
    commit that `ros2_ws.repos` pins
    ([ADR-0019](decisions/0019-object-service-contracts.md)). Both sides must
    build the same definition, or they cannot read each other's messages.

#### The checks

For each array, the node adds one to `arrays_received`, then runs the checks below.
An array that fails adds one to `arrays_rejected`, the log says why (at most once
every 5 seconds), and nothing of it is merged. A valid array is kept in one slot,
replacing the one before, and goes on to [the map frame](#2-into-the-map-frame).
With `memory_enabled` false, the node has no subscription and no TF listener.

The same checks guard `LocalizeObjects`, which fails as a whole when any part is
malformed. The topic and the service never disagree about what a valid array is.

??? info "What each check refuses"

    | Part | An array is refused unless |
    | ---- | -------------------------- |
    | `stream_id` | It is a UUID in canonical form |
    | `header` | `frame_id` is not empty, has no leading slash and is not the map frame. The stamp is valid and not zero, because TF reads a zero time as "the latest" |
    | `camera_info` | Its header equals the array's, with a non-zero image size and a finite non-zero focal length |
    | `classes` | At least one, all non-empty and unique |
    | `label`, `score`, `view_quality` | The label is in `classes`. The other two are finite and in [0, 1] |
    | `bbox` | Finite, sizes not negative, `theta` 0 |
    | `embedding` | Empty with an empty model, or a model the store has a vector table for, with the right length, finite and unit length. So a fake model's vector is refused |
    | `points` | Its header equals the array's. `x`, `y`, `z` float32 at offsets 0, 4, 8, little-endian, dense, height 1, `point_step` 12. Empty or 30 to 2000 points, all finite with `z` above 0 |
    | `crop` | Empty, or a JPEG with the array's header, at most 512 KiB, whose frame header says that each side is 1 to 512 pixels. The node reads that header and decodes no pixels |
    | `color_shares` | Empty, or 12 finite shares that are not negative and sum to 1 |
    | The stamp's age | At most `max_array_age_s` (2 s) old and at most 5 ms ahead of the node's clock. Otherwise it is `STALE`, not `INVALID`. An array that arrives before the first clock sample counts as rejected |

#### LocalizeObjects

`LocalizeObjects` uses the same rules to give one result per detection, in order. It
stores nothing.

| Case | Status |
| ---- | ------ |
| Any check fails | `INVALID` or `STALE` for the whole request, with no results |
| The request names another map | `WRONG_MAP`, with no results |
| No detections | `OK`, with no results and no lookup |
| No transform from the frame to the map at the exact stamp, within 50 ms | Each entry is `TF_UNAVAILABLE`, even one with no points, and the request is `OK` |
| An entry with no points | That entry is `NOT_FOUND` |
| Otherwise | That entry is `OK`, with the average of its points in the map frame, stamped with the array's stamp |

A failed entry leaves `centroid` at its default and `points_used` at 0, so check its
status first.

### 2. Into the map frame

The node looks up the transform from the array's `header.frame_id` to the map frame
at exactly `header.stamp`, so perception does not need to know about maps
([ADR-0012](decisions/0012-per-detection-clouds-any-frame.md)). An array with
detections waits at most 50 ms for it. An array with none is looked up without
waiting, so a gap in TF does not hold up the node's only executor. Between two
transforms, TF interpolates. A stamp before the oldest or after the newest gets no
answer, and never the nearest or the latest transform. An array with no transform
is dropped, counted as a TF miss, and logged at most once every 5 seconds.

Each detection with points becomes a map-frame detection, with the camera's pose for
its sighting row. A detection with no points is skipped. Every array that has a
transform, with or without detections, also tells where the camera looked
([Missing from view](#missing-from-view)).

Under `use_sim_time`, any `/clock` sample earlier than the node's time, even by a
nanosecond, clears the buffer's dynamic transforms. So a restarted simulation cannot
read poses from its previous run, also when it restarts within its first second. The
same sample again, or a later one, keeps them. Static transforms stay, because they do
not depend on time. On the wall clock, rcl reports no jump, so nothing is cleared.

### 3. Match a detection to a track

A track is one object being merged. Before matching, a detection whose label is in
`ignore_labels` is dropped, and its points are downsampled to one point per 2.5 cm
voxel. Then it is scored against every track of its layer whose box is within
`match_distance` of its points
([ADR-0025](decisions/0025-merge-by-overlap-and-label.md)):

- **Spatial**, from 0 to 1: the share of the detection's points that have a track
  point within `match_distance` (0.10 m). When the track answers to the detection's
  label, it is at least the share of the smaller box that the two boxes have in
  common, so a partial view of a large table still matches. A movable object skips
  the boxes, unless `recent_views` is 0. Its cloud can hold two places, and the box
  around them would match by the empty space between.
- **Visual**, from 0 to 1: the cosine of the two vectors, when both have one from
  the same model. Otherwise 1 when the track answers to the label, else
  `other_label_similarity` (0.5) for a movable track and 0 for an anchor.

The detection joins the track with the highest total, if that total is at least 1.1
and the spatial part at least 0.1. Otherwise it starts a new track. On an equal
total, a seeded anchor takes it, then a present track, then a stored one: a stool's
seat fits its seeded box and, as well, any track that a wider mask had already
joined to the seat.

Only a `present` or `missing` track with points, or a seeded anchor with its box, is
scored. A detection of the object in the robot's hand goes to the `held` track
before any scoring, and a held track takes no other detection
([Held, missing and handed over](#held-missing-and-handed-over)).

**Layers.** A label in `anchor_labels` (chair, table, shelf, cabinet, sofa) makes an
anchor, and any other label a movable object. A detection never joins a track of the
other layer.

**Names.** A movable track answers to every label it was ever given, because the
detector calls a small object `cup` from one view and `bowl` from another. An anchor
answers only to its main label, the one given most often, so a sofa that the
detector sometimes calls `table` does not also pull in a table next to it.

??? info "Why these rules: what the Chula drive showed"
    Vision sends a vector with about 5% of detections, so most matches run on
    labels. With the proposed rule, where another label never matched, each object
    that was found split into 2.1 tracks on average, and 5 tracks stood for nothing.
    AMCL's correction of the odometry, measured at the robot, was about 0.3 m for
    most of the drive and peaked near 0.5 m. Views of one object landed 0.10 to
    0.20 m apart, which set `match_distance`. Letting furniture join under another
    name made a table swallow a stool, so without vectors, anchors keep strict names.
    The numbers after the change are in
    [ADR-0025](decisions/0025-merge-by-overlap-and-label.md).

### 4. Merge

- **Points:** the detection's points are added to the track's and downsampled again,
  so the cloud stops growing once the object is fully seen. A track keeps at most
  20 000 points, chosen evenly.
- **Labels:** the label's count goes up by one. The track's label is the one with the
  highest count.
- **Embedding:** a sum of the vectors, weighted by the detector's score, scaled to
  length 1 when read. One model per track: a vector of another model starts the sum
  again, and the next save removes the object's vector of the old model.
- **Counts:** `n_detections` goes up by one. `n_views` goes up once per array, so
  two detections in one camera frame are one view. An array is known by its stamp.
  A track holds only the stamps its store rows do not have yet; the save counts the
  rest (see [6. Save](#6-save)).
- **Sighting:** the label, score, number of points, centre, view quality, camera pose
  and colour shares, kept until the next save writes them to `object_observation`.

A seeded anchor is a fixed track: it has a box and no points. A detection with its
label inside its box joins it and changes only its counts and times. A detection
with another label makes a track of its own, which the next upkeep merges into the
seeded anchor when it lies mostly inside its box (step 5).

### 5. Upkeep

Every `merge_period_s` (2 s), the node runs one round. A `held` object that has timed
out turns `missing` first
([Held, missing and handed over](#held-missing-and-handed-over)). Then:

1. **Denoise.** Each track that changed keeps its largest DBSCAN cluster (8 cm, at
   least 8 points). Depth images smear points along object edges, and these fall
   off as small clusters. A movable object first checks whether it moved. Of the
   newest viewpoint's other detections, a group must lie at another place than the
   newest spot (step 2). The group must reach `spot_views`, as the spot does. It
   must end before the spot begins: groups that alternate are two objects side by
   side. The horizontal box of its points must not overlap the spot's: overlapping
   groups are drift, a nudge or two sides of a large object. And it must end at most
   `move_gap_s` (10 s) before the spot begins: a later visit to the same pose
   carries another localization. When such a group exists, one localization has
   shown the object at two places. The track then keeps the move's arrival: the time
   of the spot's oldest detection, the viewpoint, and the spot. The recent detections
   keep only those since the arrival. A merge with another track keeps the newest
   detections of both, which can be older, and the settle drops those. The cloud
   keeps the place it left until that viewpoint sees the object at an agreed spot
   (`spot_views`) that is not apart from the spot it arrived at, with the spot's
   newest detection `settle_s` (5 s) after the arrival. So a bottle lifted and put
   straight back still matches its place. Then the cloud keeps only the recent
   detections since the arrival that are not apart from the spot, and the place it
   left is forgotten, with any stray detection of it during the wait. Another
   viewpoint's detections since the arrival that its localization puts apart from
   the spot are dropped too. Another viewpoint, or one stray detection, never
   settles a move. The exception is an unknown viewpoint (no recent detection has a
   camera position), which shares every viewpoint: any viewpoint settles a move
   seen from an unknown viewpoint, and a spot from an unknown viewpoint settles any
   move. The node's intake always gives a camera position, so only a direct caller
   of the memory meets it. When the arrival's viewpoint sees the object at an
   agreed spot elsewhere without a move, as when it is put back more than
   `move_gap_s` later, the move is dropped and the cloud keeps every place. The
   arrival has no time bound: its viewpoint settles it whenever it sees the object
   at the arrival's spot. A move seen again replaces the arrival, and two tracks
   that merge keep the newer arrival of the two. Detections from different
   viewpoints never start or settle a forgetting, since drift between them can be
   larger than a move, but a settle can drop theirs as above. Then the cloud takes
   in the spot again, and keeps it and the clusters it touches, so the box
   never stands apart from the cloud.
2. **Box.** The track gets an upright box: PCA on `x` and `y` only, so it turns
   about the vertical axis but always stands upright, and does not jitter. The
   extent leaves out 2% of the points on each side, so stray points do not stretch
   it. An anchor's box holds its whole denoised cloud. A movable object's box holds
   only its newest spot
   ([ADR-0032](decisions/0032-movable-box-from-the-newest-spot.md)). The memory keeps
   its `recent_views` (10) newest detections. Of those, it takes the ones whose
   camera stood within `viewpoint_distance` (0.05 m) of the newest camera, the
   camera of the newest detection that has one, and those with no camera
   position. Detections from two known viewpoints are never taken together. Each of
   these has a group: the detections whose centres lie within `spot_distance`
   (0.04 m) of its own. The spot is the group of the newest detection whose group
   reaches `spot_views` (3), or else the largest group, the newest one's on a tie.
   The box is measured on the spot's points, after its own largest DBSCAN cluster.
   So a lone stray mask never moves the box, an object moved in front of a still
   camera moves it after three detections (about 1.4 s on the robot), and a new
   viewpoint moves it at once. An object loaded from the store keeps its stored box
   until a detection joins it.
3. **Surface.** An anchor gets the height of its highest dense layer of points
   ([ADR-0026](decisions/0026-anchor-surfaces-and-on-relations.md)). The box top is
   the top of the tallest thing on the table, and this is the table.
4. **Ghosts.** A track that is not confirmed and has not been seen for 15 s is
   dropped. It never had an id or a row.
5. **Duplicates.** Two tracks of one layer that overlap by at least half are one
   object when their vectors are alike (cosine 0.8 or more). Without vectors, they
   must share a label (for anchors, the same main label), or be movable objects
   that overlap by at least 60%. An anchor track with at least 80% of its points
   in a seeded anchor's box, grown by `match_distance`, is that anchor, whatever
   its label (`seed_containment`). Only tracks that a detection could join take
   part: a `held` object is in the hand, wherever its cloud says. The track that
   keeps its id is a seeded anchor, then a stored track, then a `present` one, then
   the one seen most, so a stored object is never merged into a track the store
   does not hold. When a `missing` object absorbs a `present` track, the arrays that
   showed that track count toward `revive_views`, as if its detections had joined
   the missing object ([Missing from view](#missing-from-view)). A seeded anchor
   keeps its own label, and counts what it absorbs under that label. Two seeded
   anchors never merge.
   The merged track is denoised, boxed and measured again at once, so the save
   that follows writes geometry measured on the merged track: its cloud, or a
   movable track's newest spot.

A track is **confirmed** once it has been seen in `confirm_views` arrays (3). Only a
confirmed track gets an object id and a row, so a one-off false detection never
reaches the store.

An anchor track the memory made is not confirmed while more than half of its
detections are **thin**, however often it is seen. A detection is thin when its
points span less than `slab_thickness` (0.05 m) across their main horizontal
direction, measured as the box is. That is a wall, a partition or an open door that
the detector named as furniture. Each detection comes from one camera pose, so
drift between views cannot thicken it, as it thickens the merged cloud. It is
measured without its points less than `slab_floor_clearance` (0.05 m) above the
map's floor. When one DBSCAN cluster holds at least `slab_cluster_share` (80%) of
the rest, it is measured on that cluster and the clusters within
`slab_cluster_gap` (0.5 m) of it. A mask of a wall's end can take in the floor in
front of it and the seat of a stool a metre away, which make it look deep, while a
stool's legs, or a chair's seat beside its back, seen apart, are all of it.
Only a detection with at least `slab_min_points` points (50, after downsampling and
those two steps) is measured, and the track needs `confirm_views` measured detections before it is
confirmed: a sparse fragment, such as a partition's end seen from afar, says nothing
of its shape. The track stays in memory while it is seen, so views that show its
depth later confirm it, and it goes as a ghost once unseen
([ADR-0029](decisions/0029-walls-named-as-furniture.md)).

### 6. Save

After each round, the confirmed tracks that changed are written in one transaction
(`object_memory.persistence.save`):

| What | Where |
| ---- | ----- |
| A merged object becomes a tombstone, `state` `merged`, pointing to the winner | `object.merged_into` |
| A new object gets an id from a reserved block, `state` `present`, `p_exist` 0.9, `source` `perception` | `object` |
| The state, `p_exist` and gripper frame. The box is valid (`geometry_valid`) only while the object has one and is not held, and `last_verified` moves only while it is present | `object` |
| Each state change the memory made itself: `not_seen_in_view`, `seen_again` or `held_timeout` | `object_event` |
| The box, room, label, counts, times and best view. An object without a box, which left the hand, keeps its last place and cloud | `object`, `object_box` |
| The views, counted against the stored sightings | `object.viewpoints` |
| The cloud, as float32 `x`, `y`, `z` | `object_cloud` |
| The embedding, in its model's table only, and the length of its weighted sum | `object_<model>`, `object.fingerprint_weight` |
| The label counts | `object_label` |
| The sightings since the last save | `object_observation` |
| An anchor's top surface, key `object-<id>-top` | `surface` |
| Each present movable object's `on` relation, or its removal. A held or missing object rests on nothing | `object_relation` |

A seeded anchor that was seen again changes only its counts, times and sightings,
never its geometry. A failed save rolls back, also when the `COMMIT` itself fails,
is logged, and is tried again next round, with the tracks unchanged.

**Views.** The views of an object are the arrays its stored sightings hold, and
those of every object merged into it, plus the new arrays the store does not hold
yet. So an array two merged objects both saw counts once, and memory keeps only the
stamps since the last save. A save starts from the stored count, finds the
objects merged into the object, and looks each new array up in their sightings
with the `(object_id, ts)` index, so it does not read the history. The first save
of a track in a process, and the first after it absorbed a stored object, count
the stored sightings instead, which takes longer the longer the history; that count
also corrects one an older build stored.

The ids are reserved before the transaction, in their own committed one, so a crash
or a failed save can leave gaps but never gives an id twice
([Object ids and tombstones](database.md#object-ids-and-tombstones)). A crash loses
the merging since the last save, at most `merge_period_s`. On Ctrl-C, the node runs a
last round without publishing, and ignores a second SIGINT while it does, because
`pixi run` forwards a terminal's Ctrl-C to a child that already got it.

### 7. Restart

At start, the node loads the map's live objects that came from perception or are
anchors, with their clouds, label counts, vectors, states, `p_exist`, gripper frames
and `on` relations. It loads an object with a measured box, and a `held` one
without: that one still takes only the detections in its hand, and its
`held_timeout_s` counts from its latest `held` event, or from a later detection in
the hand. A `handed_over` object, and a `missing` one without a box, are not
loaded. A seeded anchor, which has no cloud, loads as a fixed track. So a restarted
node goes on merging into the same objects and ids.

Three things make a restart merge as an uninterrupted run would:

- **The embedding's weight.** The stored vector is the direction of the weighted
  sum, and `object.fingerprint_weight` its length. The node rebuilds the same sum,
  so later vectors move it as much as before. A row saved without the weight
  counts as one detection.
- **The top surface.** An anchor the memory made gets back the height of its
  surface `object-<id>-top`, not its box top, which the things on it push up.
- **The views.** They live in the stored sightings, so two stored objects that saw
  the same arrays and merge after a restart count those arrays once.

Three things do not survive a restart, since they live in memory only. A movable
object's recent detections are gone, so it keeps its stored box until a detection
joins it. A move that waits for `settle_s` is gone too, so the cloud keeps the place
the object left, until one viewpoint sees it move again and it stands `settle_s` at
the new place ([ADR-0032](decisions/0032-movable-box-from-the-newest-spot.md)). And
the clear views counted toward `missing_views`, and the arrays counted toward
`revive_views`, count from 0 again.

## Parameters

All are read-only, and read once at start in memory mode.

| Parameter | Default | What it does |
| --------- | ------- | ------------ |
| `objects_topic` | `/walkie_vision/objects` | The `ObjectDetectionArray` topic |
| `merge_period_s` | 2.0 | Seconds between rounds of upkeep and saves. Above 0. A move in front of a still camera is seen only by an upkeep that still finds `spot_views` detections of the old place among the `recent_views` newest, beside the new spot. With those at their defaults and one detection of the object per array every 0.46 s, up to about 2.3 s sees every move. A longer period, or two detections of the object per array, misses some, and the cloud then keeps both places (see [Known limits](#known-limits)) |
| `confirm_views` | 3 | Arrays that must show a track before it is stored. At least 1 |
| `anchor_labels` | `[chair, table, shelf, cabinet, sofa]` | Labels that make anchors |
| `ignore_labels` | `[wall, floor, ceiling, door, window]` | Labels dropped before matching |
| `match_distance` | 0.10 | Metres within which a point overlaps a track. Above 0 |
| `other_label_similarity` | 0.5 | The visual value of another label for a movable track, in [0, 1]. 0 means only the same label joins without vectors |
| `slab_thickness` | 0.05 | Metres. An anchor the memory made is not stored while more than half of its measured detections are thinner. Finite and at least 0; 0 turns the rule off, with its need for measured detections |
| `recent_views` | 10 | The newest detections a movable object keeps to measure its box on its newest spot. At least 0; 0 measures the box on the whole cloud, keeps every place in the cloud and matches by the box around them, as before ADR-0032 |
| `gripper_frames` | `[openarm_right_hand_tcp, openarm_left_hand_tcp]` | The hands' TF frames a `set_object_state` grasp may name. At least one, none blank. Each array looks them up at its stamp without waiting, and a frame TF does not hold then is left out |
| `max_array_age_s` | 2.0 | Seconds. An older array is refused as `STALE`, here and in `localize_objects`. On the robot, arrays arrive 0.6 to 1.7 s after their stamp. Finite and above 0 |
| `missing_views` | 5 | Clear views of a present object's empty place that turn it `missing` ([Missing from view](#missing-from-view)). At least 1 |
| `missing_min_s` | 2.0 | Seconds from the first of those clear views to the last. Finite and at least 0 |
| `revive_views` | 2 | Arrays with detections that must join a `missing` object, at distinct stamps, before it is `present` again. At least 1 |
| `min_clear_range_m` | 0.40 | Metres. A box centre nearer the camera is not in clear view. Above 0 and at most `max_clear_range_m` |
| `max_clear_range_m` | 2.20 | Metres. A box centre farther away is not in clear view. Finite |
| `frustum_margin_px` | 40 | Pixels. A box centre that lands this close to the image border is not in clear view. At least 0 |
| `hand_occlusion_px` | 80 | Pixels. A gripper that lands this close to a box centre, and is not 0.15 m or more behind it, hides it. At least 0 |
| `max_camera_speed_mps` | 0.02 | Metres per second. An array taken while the camera moved faster since the array before has no clear view. Finite and at least 0 |
| `max_camera_turn_radps` | 0.05 | Radians per second. The same for the camera's turn. Finite and at least 0 |
| `seen_from_radius_m` | 0.3 | Metres. Only a camera this close to the camera of one of an object's recent detections has a clear view of it. Finite and at least 0 |

A value out of range stops the start. The other constants, such as the voxel size,
the thresholds and the DBSCAN settings, are fields of `MergeConfig` in
`object_memory/fusion.py`. So are the newest spot's `viewpoint_distance`, `spot_distance`,
`spot_views`, `move_gap_s` and `settle_s`, and `held_timeout_s` and `hand_absorb_radius_m`.
The replay tool can override every field.
`MergeConfig` refuses a negative or non-finite `move_gap_s` or `settle_s`, either of
which could turn forgetting off without a word, and the same for `missing_min_s`,
`held_timeout_s` and the three camera limits above. 0 is allowed for all: a
`move_gap_s` of 0 never sees a move, and a `settle_s` of 0 forgets the place left at
the upkeep that sees the move.

## What other programs see

### The services and the snapshot

The object reads (`search_objects`, `get_object`, `find_near`, `get_room_contents`,
`find_objects`) read the stored rows, so they return the memory's objects as soon as
they are saved, with their layer, labels, room, box and `on` relations
([The object contract](database.md#the-object-contract)). A movable object on an
anchor's top has `place` the top's key and `place_anchor_id` the anchor's id. The key
is `object-<id>-top` for an anchor the memory made and the seed's key, as
`coffee_table_top`, for a seeded one, so a client reads the anchor from the id and
never parses the key. An agent's tool for a
language model strips the poses, and reports sizes only for a measured box
([For agent clients](database.md#for-agent-clients)).

`/walkie_database/objects/snapshot` is the store as it was at start, with
`sequence` 0, and is published again with the next `sequence` after each
`set_object_state` change. The memory's other changes reach viewers through the
markers, and clients through the services.

### Held, missing and handed over

A skill reports through `set_object_state` that the robot grasped an object
(`grasp_succeeded`, from `present` or `missing`), lost it from the hand
(`grip_lost`), put it down at an unknown place (`place_succeeded`), or handed it over
(`hand_over_succeeded`), each of the last three from `held`. Only a movable object
changes state: an anchor is refused with `INVALID`, and nothing is written. The row
changes first, in one transaction with an `object_event` and the request's ledger
row, and the memory's track follows once that has committed. The object's state
changes that the memory made itself and has not saved yet are dropped then, since
the event just written starts from the row's state.

- A `held` object keeps its points in memory and merges with nothing. It takes a
  movable detection whose centre lies within `hand_absorb_radius_m` (0.22 m) of its
  gripper at the array's stamp, when it answers to the label or looks like it and no
  confirmed present object's centre lies nearer. Such a detection adds to its
  detection count and moves its last-seen time, but changes no points, box or
  labels. So the cup in the hand never grows a second track, stretches its box, or
  takes the name the detector gives it half hidden by the fingers. Its box is not
  valid and it rests on nothing. It reloads after a restart, and turns `missing`
  after `held_timeout_s` (3600 s) with no new state and no detection in the hand
  (cause `held_timeout`). The head camera rarely sees the hand during a carry, so the
  limit outlasts a task. It clears a hold that no one ended, such as one left from the
  day before.
- An object that `set_object_state` makes `missing`, or that times out in the hand,
  has no box or points in memory and a `p_exist` of 0.1, unlike one that turned
  missing from view (see below). A cup seen at its old place again is a new object.
  A restart does not load such an object, and a grasp that names it later brings it
  back into the memory `held`.
- A `handed_over` object leaves the memory. Its row stays for `get_object` and the
  audit, and a default search leaves it out.

The markers and the cloud show present objects only, and `find_objects` returns
present objects only.

### Missing from view

Every array, with or without detections, also tells where the camera looked: its
`camera_info`, the camera's pose at its stamp and the `classes` the detector was asked
for. A confirmed `present` movable object that none of the array's detections joined
counts a clear view of its empty place when all of these hold:

- the camera stood still since the array before: it moved at most
  `max_camera_speed_mps` (0.02 m/s) and turned at most `max_camera_turn_radps`
  (0.05 rad/s), measured from that array when it is at most 1 s older. The first
  array after a longer gap has no clear view;
- the camera stands within `seen_from_radius_m` (0.3 m) of the camera of one of the
  object's recent detections (`recent_views`). An object loaded from the store and
  not seen since has no recent detections, and any camera will do;
- no detection of a label the object answers to has its centre within
  `match_distance` (0.1 m) of the object's box, even one that joined another object;
- its label is in the array's `classes`;
- its box centre lies `min_clear_range_m` to `max_clear_range_m` (0.4 to 2.2 m) in
  front of the camera, and lands at least `frustum_margin_px` (40 px) inside the image;
- no detection of the array covers that pixel with its 2D box and has its nearest
  point 0.05 m nearer. A detection with no points covers what is under it;
- no other present object's projected box covers that pixel with its centre 0.05 m
  nearer;
- no gripper lands within `hand_occlusion_px` (80 px) of it, unless it is 0.15 m or
  more behind it.

After `missing_views` (5) clear views, the last at least `missing_min_s` (2 s) after
the first, the object turns `missing` with a `p_exist` of 0.1, and the store records
an `object_event` with the cause `not_seen_in_view`. A view that is not clear counts
nothing, and a detection that joins the object starts the count again. The object
keeps its box and points, so detections at its place still join it. Once detections
of `revive_views` (2) arrays with distinct stamps have joined it, it is `present`
again (cause `seen_again`). The arrays of a present track that merges into it count
too ([5. Upkeep](#5-upkeep), Duplicates). On an equal match a present object takes a
detection before a missing one.

The first three rules come from replaying `chula-drive-01`, where nothing moves.
Without them, 8 of its 23 stored objects turned missing. In the simulation the
detector found 99% of the objects in clear view while the camera stood still, about
half while it moved at 0.02 to 0.2 m/s, and none faster. Standing still, it still
never found a flat plate from 1.8 m away, nor a chips bag, which it had called a cup
or a bottle, from 0.5 m beside where it had. And one bottle's detections joined a
duplicate track of it 0.13 m away. With the rules, no object turns missing on that
drive, and no object reaches more than 2 of the 5 clear views.

### RViz and Foxglove

| Topic                                 | Type                               | What it shows                                          |
| ------------------------------------- | ---------------------------------- | ------------------------------------------------------ |
| `/walkie_database/objects/markers`    | `visualization_msgs/MarkerArray`   | The whole memory, starting with a `DELETEALL`          |
| `/walkie_database/objects/cloud`      | `sensor_msgs/PointCloud2`          | Every object's merged points: `x`, `y`, `z`, `rgb` by label, and `object_id`. A movable object's cloud can hold a place it stood before as well as the newest, and its box only the newest |

The marker namespaces:

| Namespace | One marker per | What it is |
| --------- | -------------- | ---------- |
| `objects` | Object | A translucent box, coloured by label. Anchors are fainter than movable objects |
| `labels` | Object | `#<id> <label> (<detections>)` above the box |
| `relations` | `on` relation | A line from the object's bottom down to the anchor's surface, and the word `on` |

Both are in the map frame, published after each round that changed something, and
once at start: on the wall clock at once, in a simulation after the first `/clock`
sample. They are transient local, like `/robot_description`, so a viewer opened later
still receives the latest message. In RViz, set **Durability Policy** to
**Transient Local** on the display, or it waits for the next change. Foxglove
subscribes with the publisher's durability through the Foxglove bridge.

### MoveIt

Not built. The plan: send confirmed objects to MoveIt as
`moveit_msgs/CollisionObject` boxes, inside `moveit_msgs/PlanningScene` messages with
`is_diff` set, so the node adds and removes only its own objects, with ids like
`walkie_database/42`.

!!! warning "Open questions"
    - **Grasping.** MoveIt refuses to plan the gripper into a collision box.
      Before a grasp, the target must be attached to the gripper or removed
      from the scene, and the node must stop sending it back until it is
      released. Who asks, and how, belongs with walkie-agent-ros's arm
      manipulation design. The
      [page at commit `91ffe25`](https://github.com/EIC-Robocup-2026/walkie-agent-ros/blob/91ffe25cc411700e2fac33adbbd815998a3296c9/docs/architecture/manipulation.md)
      is the last one published. The agent plans to replace it, and the replacement
      is not published yet.
    - **Planning frame.** MoveIt keeps world objects fixed in its planning
      frame. If walkie-ros plans in a frame attached to the robot, such as
      `base_link`, the objects would drive along with it. Check the virtual
      joint in walkie-ros's SRDF before building this.

## Re-tune with a recording

Record the detection topic with TF and the clock, then replay it offline as often as
needed. The replay runs the node's own code and needs no ROS graph
([ADR-0027](decisions/0027-replay-a-recording-offline.md)):

```bash
pixi run ros2 bag record -s mcap /walkie_vision/sim/objects /tf /tf_static /clock
pixi run memory-replay <bag folder> --truth tools/truth/chula_pat14_6.json --set match_distance=0.15
```

[Step 4 of the setup page](../setup/15-scene-graph-demo.md#step-4-replay-the-recording-offline)
explains the output.

## Known limits

- **Only a clear view finds an object gone.** An object that someone else takes away
  stays `present` until the camera has looked at its place clearly enough
  ([Missing from view](#missing-from-view)), and an object the robot never looks at
  again never turns missing. The robot must stand still within 0.3 m of a camera
  position that one of the object's recent detections came from, and its clear
  views must span at least 2 s: a robot that drives past the place, or looks at it
  from elsewhere, never finds the object gone. Localization that jumps while
  the robot stands still also stops the count for that array. `report_sighting`
  still answers `NOT_READY`.
- **A twin at the place keeps an object present.** A detection of the same label
  within `match_distance` of the object's box blocks the clear view, so an object
  moved by about its own width, whose detections then start or join another track,
  stays `present` beside it.
- **Furniture in front of an object hides it.** A table's detection or box that covers
  an object on it and reaches nearer the camera blocks every clear view of that
  object, so an object taken off a table seen from the front may stay `present`. The
  check compares the nearest point of a detection and the centre of a box, not depth
  at the object's pixel.
- **Clear views add up over any time.** Views that are not clear neither count nor
  reset, so five clear views spread over a long time turn an object missing, and
  revival has no time window either.
- **The hand is found by TF only.** An array whose stamp the gripper's transform does
  not reach yet treats the object in the hand as any other detection, and three such
  arrays store it as a new object. An object that is not confirmed yet counts for
  the held object while it lies within `hand_absorb_radius_m` of the full hand.
- **A state change of an object merged in memory but not yet saved is lost.** After
  a failed save, `set_object_state` on that object's id still changes its row, and
  the next save tombstones the row into the object that absorbed it, which keeps its
  own state.
- **Top surfaces only.** A shelf's inner levels are not found, so an object inside a
  shelf gets no relation, and the memory never stores `inside`.
- **The detector's labels set the layers.** A strip of the sofa that the detector
  calls a table becomes a table anchor of its own. Seeding the furniture avoids it
  ([ADR-0028](decisions/0028-seeded-anchors-own-their-box.md)). A wall or a door
  called a chair or a cabinet is held back as a slab
  ([ADR-0029](decisions/0029-walls-named-as-furniture.md)).
- **Furniture seen from one side only can look like a wall.** A cabinet seen mostly
  head-on is a slab, and is not stored until at least half of its measured
  detections show its depth.
  Seed it if the robot seldom sees its side. Furniture seen only as sparse
  fragments, from afar or mostly hidden, is never measured and never stored.
- **A wall is thin only in simulated depth.** Simulated depth has no noise, so a
  wall's detection spans under 3 cm. A real depth camera spreads a wall's points
  along each ray, so check `slab_thickness` on a real recording before relying on
  the rule. The rule also takes the floor to be at z 0 in the map frame: on a map
  whose floor is higher, the floor in a mask is measured with the wall.
- **A mask that takes in a neighbour misleads one view.** A wall measures deep when
  its mask also takes in something within `slab_cluster_gap` of it, or more than a
  fifth of its points elsewhere. Furniture measures thin when a slab-like part, such
  as a chair's back, holds four fifths of the points and the rest is farther away.
  Only a majority of such views changes a track's verdict.
- **Localization error becomes merging error.** Two objects closer than
  `match_distance` with a shared label can merge, and an object seen from two poses
  that disagree by more than it can split.
- **A movable object's box is in the localization of its newest viewpoint.** With
  drift, that is not where the object is in the map. On `chula-drive-01`, the five
  objects seen until the end of the drive (about 580 s) had their first ten views
  0.02 to 0.09 m from the truth and their last ten 0.18 to 0.22 m away, nearly all
  along −x. A box from only the last 10 or 20 views was about the right size but lay
  mostly beside the object (about 20% of its footprint on average), with its centre
  0.135 m from the truth on average. A box of every view covered 92% of the
  footprint, but came out several times as wide as the object (0.37 by 0.27 m for
  a mug of 0.12 by 0.08 m), with its centre 0.094 m off. The robot's own pose
  carries the same drift at that moment, so a grasp aimed at the newest view's box
  reaches the object, and one aimed at the box of every view misses it by the
  difference ([ADR-0032](decisions/0032-movable-box-from-the-newest-spot.md)). A client that
  reports where an object is in the map, or drives back to it after the localization
  has changed, should look again first.
- **One viewpoint sees one side.** A box from one viewpoint holds the side facing the
  camera. Its depth is short, and its centre lies toward the camera by up to half the
  object's depth, about 0.02 m for a bottle. A grasp should allow for it.
- **A moved object forgets its old place only when one viewpoint saw it move.** Its
  box follows it either way. When one viewpoint saw the object leave a place within
  `move_gap_s` (10 s), its cloud forgets that place once the same viewpoint has seen
  the object stand `settle_s` (5 s) at the new one. Then
  `/walkie_database/objects/cloud` and `get_object` with `include_cloud` show only
  the new place. Before then, a second object set down at the old place joins the
  track, as the first one put straight back would. A move counts as seen only when
  an upkeep still finds `spot_views` detections of the old place among the
  `recent_views` newest, beside the new spot. Detections of the object on its way,
  detections well under the robot's 0.46 s apart, or two detections of the object
  in one array, can push those out first. Whether the move is seen then depends on
  when upkeep runs, and a carry seen five times in the hand is never seen as a move.
  With one detection per array every 0.46 s, the old place's detections stay beside
  the new spot for about 2.3 s, so a `merge_period_s` above that can miss a move as
  well. A move no single viewpoint saw keeps both places in the cloud: the robot
  looked away, came back later, saw each place from another pose, or saw the object
  on its way. So does a move in front of two cameras that take turns, further apart
  than `viewpoint_distance`: they share the `recent_views` newest detections, so
  neither holds `spot_views` of both places. A restart while a move waits for
  `settle_s` loses the move, and the cloud keeps the place left as well. A second
  object set down at the old place then joins the track. When two tracks that each
  wait on a move merge, only the newer move waits on, so when the older one's
  viewpoint differs, the place it saw the object leave stays in the cloud until the
  newer move settles. An
  object moved further than `match_distance` from its cloud becomes a new object,
  and the old one stays `present` where it was until clear views of its empty place
  turn it `missing` ([Missing from view](#missing-from-view)).
- **Four cases split an object.** A still object whose localization drifts round a
  ring of 0.2 m and then returns inside it becomes two objects. A bottle held aside,
  or set down elsewhere, for longer than `settle_s` in front of a still camera, and
  then put straight back further than `match_distance` from where it was held,
  becomes two objects too. So does a bottle held aside and put back unseen, when the
  same camera pose comes back more than `move_gap_s` later with a localization that
  puts it where it was held: a waiting move has no time bound, so that visit
  settles it and the cloud forgets where the bottle stands. And a settle drops
  another viewpoint's detections since the arrival that its localization puts
  apart from the spot, so that viewpoint's next detection can start a second object
  ([ADR-0032](decisions/0032-movable-box-from-the-newest-spot.md)).
- **Seeded anchors keep their seeded geometry**, even when the camera sees them
  elsewhere.
- **A seeded anchor takes in furniture that stands inside its box.** A chair pushed
  under a seeded table, with 80% of its points inside the table's box, merges into
  the table unless the chair is seeded too.
- **An array is known by its stamp.** Two arrays with one stamp count as one view.
  One detection topic never repeats a stamp, but a restarted simulation starts its
  clock again, so restore the store before each simulated run, as the demo does.
- **The values are tuned on one simulated drive.** Real camera data needs its own
  recording.

## Decisions

??? note "ADR-0011: Merge clouds in memory, store only the merged result · Proposed"

    --8<-- "architecture/decisions/0011-merge-clouds-in-memory.md:body"

??? note "ADR-0012: Perception sends one cloud per detection, in the camera frame · Proposed"

    --8<-- "architecture/decisions/0012-per-detection-clouds-any-frame.md:body"

??? note "ADR-0013: Publish confirmed objects to RViz and MoveIt as boxes · Proposed"

    --8<-- "architecture/decisions/0013-publish-boxes-to-rviz-and-moveit.md:body"

??? note "ADR-0025: Merge detections by overlap and label when they have no embedding · Proposed"

    --8<-- "architecture/decisions/0025-merge-by-overlap-and-label.md:body"

??? note "ADR-0026: Measure an anchor's top surface from its points, and derive `on` from geometry · Proposed"

    --8<-- "architecture/decisions/0026-anchor-surfaces-and-on-relations.md:body"

??? note "ADR-0027: Tune the object memory by replaying a recording offline, through the node's own code · Proposed"

    --8<-- "architecture/decisions/0027-replay-a-recording-offline.md:body"

??? note "ADR-0028: A seeded anchor owns its box, whatever the detector calls what is inside · Proposed"

    --8<-- "architecture/decisions/0028-seeded-anchors-own-their-box.md:body"

??? note "ADR-0029: An anchor the memory made is not stored while most of its detections are thin slabs · Proposed"

    --8<-- "architecture/decisions/0029-walls-named-as-furniture.md:body"

??? note "ADR-0032: A movable object's box is measured on its newest spot · Proposed"

    --8<-- "architecture/decisions/0032-movable-box-from-the-newest-spot.md:body"
